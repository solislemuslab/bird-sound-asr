# Pretrained components

Both models are used frozen; nothing here is trained on bird audio by this repository.

| File | What | Where to get it |
|------|------|-----------------|
| `checkpoints/vae_weights_1d.pth` | 1D KL-regularized VAE of Make-An-Audio 2 (`AutoencoderKL1D`, 80 mel bins -> 20 x 156 latent for a 5 s clip), state dict | [vae_weights_1d.pth (Google Drive)](https://drive.google.com/file/d/1jN8TKfcLLvlubxE8ZwsKUtAHHBhNAw9c/view?usp=sharing) |
| `checkpoints/bigvgan/best_netG.pt` | BigVGAN vocoder (16 kHz, 80-bin mel) released with Make-An-Audio 2 | [Make-An-Audio 2 BigVGAN weights (Google Drive)](https://drive.google.com/drive/folders/13Q9yoxrE83EahAb_7BaeawwjYE4QVGF8?usp=drive_link) |
| `checkpoints/bigvgan/args.yml` | BigVGAN architecture config matching `best_netG.pt` | ships with the repository |

Expected layout:

```
checkpoints/
├── vae_weights_1d.pth
└── bigvgan/
    ├── args.yml
    └── best_netG.pt
```

Download both files into `checkpoints/`, e.g. with [gdown](https://github.com/wkentaro/gdown):

```bash
pip install gdown
gdown 1jN8TKfcLLvlubxE8ZwsKUtAHHBhNAw9c -O checkpoints/vae_weights_1d.pth
gdown --folder 13Q9yoxrE83EahAb_7BaeawwjYE4QVGF8 -O checkpoints/   # BigVGAN: args.yml + best_netG.pt
```

The paths are set by `pretrained.vae_weights` and `pretrained.vocoder_dir` in the config.
