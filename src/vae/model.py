"""
AutoencoderKL1D: the 1D KL-regularized VAE of Make-An-Audio 2, used frozen.

Input:  [B, 80, T]   log-mel spectrogram (mel bins as channels)
Latent: [B, 20, T//2] -> flattened to D = 3120 for a 5 s clip
Output: [B, 80, T]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ---------------------------------------------------------------------------
# Building blocks (matching Make-An-Audio-2 / AudioSep2)
# ---------------------------------------------------------------------------

def nonlinearity(x):
    """Swish activation."""
    return x * torch.sigmoid(x)


def Normalize(in_channels, num_groups=32):
    return nn.GroupNorm(num_groups=num_groups, num_channels=in_channels, eps=1e-6, affine=True)


class ResnetBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels=None, conv_shortcut=False,
                 dropout=0.0, temb_channels=0, kernel_size=3):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = Normalize(in_channels)
        self.conv1 = nn.Conv1d(in_channels, out_channels,
                               kernel_size=kernel_size, stride=1,
                               padding=kernel_size // 2)
        if temb_channels > 0:
            self.temb_proj = nn.Linear(temb_channels, out_channels)
        self.norm2 = Normalize(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels,
                               kernel_size=kernel_size, stride=1,
                               padding=kernel_size // 2)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = nn.Conv1d(in_channels, out_channels,
                                               kernel_size=kernel_size, stride=1,
                                               padding=kernel_size // 2)
            else:
                self.nin_shortcut = nn.Conv1d(in_channels, out_channels,
                                              kernel_size=1, stride=1, padding=0)

    def forward(self, x, temb=None):
        h = x
        h = self.norm1(h)
        h = nonlinearity(h)
        h = self.conv1(h)

        if temb is not None:
            h = h + self.temb_proj(nonlinearity(temb))[:, :, None]

        h = self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x + h


class AttnBlock1D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels
        self.norm = Normalize(in_channels)
        self.q = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.k = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.v = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.proj_out = nn.Conv1d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        h_ = self.norm(x)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        b, c, t = q.shape
        q = q.permute(0, 2, 1)          # [B, T, C]
        w_ = torch.bmm(q, k)            # [B, T, T]
        w_ = w_ * (int(c) ** (-0.5))
        w_ = F.softmax(w_, dim=2)

        w_ = w_.permute(0, 2, 1)        # [B, T, T]
        h_ = torch.bmm(v, w_)           # [B, C, T]
        h_ = self.proj_out(h_)
        return x + h_


class Downsample1D(nn.Module):
    def __init__(self, in_channels, with_conv=True):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            self.conv = nn.Conv1d(in_channels, in_channels,
                                  kernel_size=3, stride=2, padding=0)

    def forward(self, x):
        if self.with_conv:
            x = F.pad(x, (0, 1), mode="constant", value=0)
            x = self.conv(x)
        else:
            x = F.avg_pool1d(x, kernel_size=2, stride=2)
        return x


class Upsample1D(nn.Module):
    def __init__(self, in_channels, with_conv=True):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            self.conv = nn.Conv1d(in_channels, in_channels,
                                  kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        if self.with_conv:
            x = self.conv(x)
        return x


# ---------------------------------------------------------------------------
# Encoder / Decoder
# ---------------------------------------------------------------------------

class Encoder1D(nn.Module):
    def __init__(self, *, ch, out_ch, ch_mult=(1, 2, 4, 8), num_res_blocks,
                 attn_layers=[], down_layers=[], dropout=0.0,
                 resamp_with_conv=True, in_channels, z_channels,
                 double_z=True, kernel_size=3, **ignore_kwargs):
        super().__init__()
        self.ch = ch
        self.temb_ch = 0
        self.num_layers = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.down_layers = down_layers
        self.attn_layers = attn_layers

        self.conv_in = nn.Conv1d(in_channels, self.ch,
                                 kernel_size=kernel_size, stride=1,
                                 padding=kernel_size // 2)

        in_ch_mult = (1,) + tuple(ch_mult)
        self.down = nn.ModuleList()

        for i_level in range(self.num_layers):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]

            for _ in range(self.num_res_blocks):
                block.append(ResnetBlock1D(in_channels=block_in,
                                           out_channels=block_out,
                                           temb_channels=self.temb_ch,
                                           dropout=dropout,
                                           kernel_size=kernel_size))
                block_in = block_out
                if i_level in attn_layers:
                    attn.append(AttnBlock1D(block_in))

            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level in down_layers:
                down.downsample = Downsample1D(block_in, resamp_with_conv)
            self.down.append(down)

        # Middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock1D(in_channels=block_in, out_channels=block_in,
                                          temb_channels=self.temb_ch, dropout=dropout,
                                          kernel_size=kernel_size)
        self.mid.attn_1 = AttnBlock1D(block_in)
        self.mid.block_2 = ResnetBlock1D(in_channels=block_in, out_channels=block_in,
                                          temb_channels=self.temb_ch, dropout=dropout,
                                          kernel_size=kernel_size)

        # End
        self.norm_out = Normalize(block_in)
        self.conv_out = nn.Conv1d(block_in,
                                  2 * z_channels if double_z else z_channels,
                                  kernel_size=kernel_size, stride=1,
                                  padding=kernel_size // 2)

    def forward(self, x):
        temb = None
        h = self.conv_in(x)
        hs = [h]

        for i_level in range(self.num_layers):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level in self.down_layers:
                hs.append(self.down[i_level].downsample(hs[-1]))

        h = hs[-1]
        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)

        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h


class Decoder1D(nn.Module):
    def __init__(self, *, ch, out_ch, ch_mult=(1, 2, 4, 8), num_res_blocks,
                 attn_layers=[], down_layers=[], dropout=0.0, kernel_size=3,
                 resamp_with_conv=True, in_channels, z_channels,
                 give_pre_end=False, tanh_out=False, **ignorekwargs):
        super().__init__()
        self.ch = ch
        self.temb_ch = 0
        self.num_layers = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.give_pre_end = give_pre_end
        self.tanh_out = tanh_out
        self.down_layers = [i + 1 for i in down_layers]

        block_in = ch * ch_mult[self.num_layers - 1]

        self.conv_in = nn.Conv1d(z_channels, block_in,
                                 kernel_size=kernel_size, stride=1,
                                 padding=kernel_size // 2)

        # Middle
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock1D(in_channels=block_in, out_channels=block_in,
                                          temb_channels=self.temb_ch, dropout=dropout)
        self.mid.attn_1 = AttnBlock1D(block_in)
        self.mid.block_2 = ResnetBlock1D(in_channels=block_in, out_channels=block_in,
                                          temb_channels=self.temb_ch, dropout=dropout)

        # Upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_layers)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks + 1):
                block.append(ResnetBlock1D(in_channels=block_in, out_channels=block_out,
                                           temb_channels=self.temb_ch, dropout=dropout))
                block_in = block_out
                if i_level in attn_layers:
                    attn.append(AttnBlock1D(block_in))

            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level in self.down_layers:
                up.upsample = Upsample1D(block_in, resamp_with_conv)
            self.up.insert(0, up)

        # End
        self.norm_out = Normalize(block_in)
        self.conv_out = nn.Conv1d(block_in, out_ch,
                                  kernel_size=kernel_size, stride=1,
                                  padding=kernel_size // 2)

    def forward(self, z):
        self.last_z_shape = z.shape
        temb = None

        h = self.conv_in(z)

        h = self.mid.block_1(h, temb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb)

        for i_level in reversed(range(self.num_layers)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](h, temb)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level in self.down_layers:
                h = self.up[i_level].upsample(h)

        if self.give_pre_end:
            return h

        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        if self.tanh_out:
            h = torch.tanh(h)
        return h


# ---------------------------------------------------------------------------
# Diagonal Gaussian
# ---------------------------------------------------------------------------

class DiagonalGaussianDistribution:
    """Posterior distribution q(z|x) parameterized by mean and log-variance."""

    def __init__(self, parameters):
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)

    def sample(self):
        eps = torch.randn(self.mean.shape, device=self.mean.device)
        return self.mean + self.std * eps

    def mode(self):
        return self.mean

    def kl(self, other=None):
        """KL divergence KL(self || other). If other is None, computes KL(self || N(0,1))."""
        if other is None:
            return 0.5 * torch.sum(
                self.mean.pow(2) + self.var - 1.0 - self.logvar,
                dim=[1, 2]
            )
        else:
            return 0.5 * torch.sum(
                (self.mean - other.mean).pow(2) / other.var
                + self.var / other.var - 1.0
                - self.logvar + other.logvar,
                dim=[1, 2]
            )

    def nll(self, sample):
        return 0.5 * torch.sum(
            (sample - self.mean).pow(2) / self.var
            + self.logvar + np.log(2 * np.pi),
            dim=[1, 2]
        )


# ---------------------------------------------------------------------------
# AutoencoderKL1D
# ---------------------------------------------------------------------------

class AutoencoderKL1D(nn.Module):
    """
    1D Variational Autoencoder with KL regularization for mel spectrograms.
    
    Input:  [B, n_mels, T]      e.g. [B, 80, 312]
    Latent: [B, latent_dim, T'] e.g. [B, 20, 156]  (T' = T / 2^len(down_layers))
    Output: [B, n_mels, T]      e.g. [B, 80, 312]
    """

    def __init__(self, input_channels=80, output_channels=80, latent_dim=20,
                 ch=384, ch_mult=(1, 2, 4), num_res_blocks=2,
                 attn_layers=None, down_layers=None, dropout=0.0,
                 kernel_size=5):
        super().__init__()

        if attn_layers is None:
            attn_layers = [3]  # effectively no attention for 3-level model
        if down_layers is None:
            down_layers = [0]

        self.latent_dim = latent_dim
        z_channels = latent_dim

        self.encoder = Encoder1D(
            in_channels=input_channels, out_ch=output_channels,
            z_channels=z_channels, ch=ch, ch_mult=ch_mult,
            num_res_blocks=num_res_blocks, attn_layers=attn_layers,
            down_layers=down_layers, double_z=True, dropout=dropout,
            kernel_size=kernel_size
        )

        self.decoder = Decoder1D(
            out_ch=output_channels, z_channels=z_channels,
            ch=ch, ch_mult=ch_mult, num_res_blocks=num_res_blocks,
            attn_layers=attn_layers, down_layers=down_layers,
            in_channels=input_channels, dropout=dropout,
            kernel_size=kernel_size
        )

        # Quantization convolutions (1x1 conv for channel projection)
        self.quant_conv = nn.Conv1d(2 * z_channels, 2 * z_channels, 1)
        self.post_quant_conv = nn.Conv1d(z_channels, z_channels, 1)

    def encode(self, x):
        """
        Encode input to posterior distribution.
        
        Args:
            x: [B, n_mels, T] mel spectrogram
            
        Returns:
            posterior: DiagonalGaussianDistribution
        """
        h = self.encoder(x)
        moments = self.quant_conv(h)
        posterior = DiagonalGaussianDistribution(moments)
        return posterior

    def decode(self, z):
        """
        Decode latent to mel spectrogram.
        
        Args:
            z: [B, latent_dim, T']
            
        Returns:
            decoded: [B, n_mels, T]
        """
        z = self.post_quant_conv(z)
        return self.decoder(z)

    def forward(self, x, sample_posterior=True):
        """
        Full forward pass: encode -> sample -> decode.
        
        Returns:
            decoded: [B, n_mels, T]
            posterior: DiagonalGaussianDistribution (for KL loss)
        """
        posterior = self.encode(x)
        z = posterior.sample() if sample_posterior else posterior.mode()
        decoded = self.decode(z)
        return decoded, posterior

    def get_latent(self, x, use_mode=False):
        """
        Convenience method: encode and return latent vector.
        
        Args:
            x: [B, n_mels, T]
            use_mode: if True, use posterior mean instead of sampling
            
        Returns:
            z: [B, latent_dim, T']
        """
        posterior = self.encode(x)
        return posterior.mode() if use_mode else posterior.sample()


def load_pretrained(weights_path, device):
    """Load the frozen VAE weights (see checkpoints/README.md for where to get them)."""
    import os

    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"VAE weights not found at {weights_path}; see checkpoints/README.md")
    model = AutoencoderKL1D().to(device)
    sd = torch.load(weights_path, map_location=device, weights_only=True)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()
    return model
