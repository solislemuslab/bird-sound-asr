"""Audio loading and the 80-bin log-mel transform matching the pretrained VAE."""
import numpy as np
import torch
import torch.nn as nn
import librosa
from librosa.filters import mel as librosa_mel_fn


def dynamic_range_compression_torch(x, C=1, clip_val=1e-5):
    """Log-scale compression."""
    return torch.log10(torch.clamp(x, min=clip_val) * C)


def dynamic_range_decompression_torch(x, C=1):
    """Inverse of log-scale compression."""
    return torch.exp(x) / C


def spectral_normalize_torch(magnitudes):
    return dynamic_range_compression_torch(magnitudes)


def spectral_de_normalize_torch(magnitudes):
    return dynamic_range_decompression_torch(magnitudes)


class MelNet(nn.Module):
    """
    Mel spectrogram extractor compatible with Make-An-Audio-2 pipeline.
    
    Takes raw audio waveform and produces normalized mel spectrogram.
    Input:  [B, T_audio] or numpy array
    Output: [B, n_mels, T_mel]   (e.g. [B, 80, 312] for 5s at 16kHz)
    """

    def __init__(self, sample_rate=16000, n_fft=1024, hop_size=256,
                 win_size=1024, n_mels=80, fmin=0, fmax=8000, device='cpu'):
        super().__init__()
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.hop_size = hop_size
        self.win_size = win_size
        self.fmin = fmin
        self.fmax = fmax
        self.device = device

        mel = librosa_mel_fn(sr=sample_rate, n_fft=n_fft,
                             n_mels=n_mels, fmin=fmin, fmax=fmax)
        self.mel_basis = torch.from_numpy(mel).float().to(device)
        self.hann_window = torch.hann_window(win_size).to(device)

    def to(self, device, **kwargs):
        super().to(device=device, **kwargs)
        self.mel_basis = self.mel_basis.to(device)
        self.hann_window = self.hann_window.to(device)
        self.device = device
        return self

    def forward(self, y, center=False):
        """
        Compute mel spectrogram from waveform.
        
        Args:
            y: [B, T] waveform tensor or numpy array, values in [-1, 1]
            
        Returns:
            mel: [B, n_mels, T_mel] log-scale mel spectrogram
        """
        if isinstance(y, np.ndarray):
            y = torch.FloatTensor(y)
            if len(y.shape) == 1:
                y = y.unsqueeze(0)
        y = y.clamp(min=-1.0, max=1.0).to(self.device)

        # Reflect-pad for STFT
        pad_size = int((self.n_fft - self.hop_size) / 2)
        y = torch.nn.functional.pad(y.unsqueeze(1),
                                    [pad_size, pad_size],
                                    mode='reflect')
        y = y.squeeze(1)

        spec = torch.stft(y, self.n_fft,
                          hop_length=self.hop_size,
                          win_length=self.win_size,
                          window=self.hann_window,
                          center=center, pad_mode='reflect',
                          normalized=False, onesided=True,
                          return_complex=True)

        spec = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
        spec = torch.matmul(self.mel_basis, spec)
        spec = spectral_normalize_torch(spec)
        return spec


def load_audio(path, target_sr=16000, target_duration=5.0):
    """
    Load audio file, resample, and pad/trim to target duration.
    
    Args:
        path: path to audio file
        target_sr: target sample rate (default 16kHz)
        target_duration: target duration in seconds
        
    Returns:
        audio: numpy array of shape [target_samples], values in [-1, 1]
    """
    audio, sr = librosa.load(path, sr=None, mono=True)

    # Resample if needed
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

    target_samples = int(target_sr * target_duration)

    # Pad or trim
    if len(audio) > target_samples:
        audio = audio[:target_samples]
    elif len(audio) < target_samples:
        padding = target_samples - len(audio)
        audio = np.pad(audio, (0, padding), mode='constant')

    # Normalize to [-1, 1]
    max_val = np.abs(audio).max()
    if max_val > 0:
        audio = audio / max_val

    return audio
