<div align="center">

  <h3>Generating the Unheard: Phylogeny-Guided Latent Generation for Ancestral Sound Reconstruction</h3>

  <p>
    <a href="https://tianyi0216.github.io/">Tianyi Xu</a><sup>1</sup>&nbsp;&middot;&nbsp;
    Shrinaath Narasimhan<sup>1</sup>&nbsp;&middot;&nbsp;
    <a href="https://evangorstein.github.io/">Evan Gorstein</a><sup>1</sup>&nbsp;&middot;&nbsp;
    <a href="https://santiago-perea.github.io/">Santiago Perea</a><sup>1</sup>&nbsp;&middot;&nbsp;
    <a href="https://yunyishen.github.io/">Yunyi Shen</a><sup>2</sup>&nbsp;&middot;&nbsp;
    <a href="https://solislemuslab.github.io/">Claudia Sol&iacute;s-Lemus</a><sup>1&#9993;</sup>
  </p>

  <p>
    <sup>1</sup> University of Wisconsin&ndash;Madison &nbsp;&nbsp;
    <sup>2</sup> Massachusetts Institute of Technology
  </p>

  <p><sup>&#9993;</sup> Corresponding author</p>

  <p>
    <a href="https://arxiv.org/abs/2609.15240">
      <img src="https://img.shields.io/badge/arXiv-2609.15240-B31B1B?style=flat-square&logo=arxiv" alt="arXiv">
    </a>
    <a href="https://github.com/solislemuslab/bird-sound-asr">
      <img src="https://img.shields.io/badge/Code-GitHub-181717?style=flat-square&logo=github" alt="Code">
    </a>
    <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License">
    <img src="https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python" alt="Python">
  </p>

</div>

---

## Overview

<p align="center">
  <img src="assets/pipeline.png" alt="Pipeline" width="100%">
</p>

What did an ancestral bird species sound like? Classical ancestral state reconstruction infers low-dimensional traits at the internal nodes of a phylogeny; this repository generates **audio** for them. Recordings of extant species are encoded into the latent space of a frozen audio VAE (**Encode**), a tree-metric linear projection $W$ with orthonormal rows maps the latents to a $K$-dimensional trait space whose squared distances track patristic distances, and Brownian-motion ancestral inference runs there (**Evolve**). Each inferred ancestral trait is lifted back to a decodable latent through a closed-form anchored inverse lift that takes its acoustic texture from the nearest real recording while matching the inferred trait exactly (**Lift**), and the VAE decoder and a BigVGAN vocoder emit a novel waveform for every internal node (**Emit**). Because the whole pipeline stays inside a decodable latent space, every ancestor receives a genuinely new sound rather than a copy of a training clip.

Paper: [arXiv:2609.15240](https://arxiv.org/abs/2609.15240). This repository contains the four-stage pipeline (`src/`), the open-data workflow that builds a dataset from Xeno-Canto recordings and a BirdTree phylogeny (`data/`), and the evaluation metrics used in the paper (`src/eval/`).

## Setup

```bash
conda create -n unheard python=3.10 -y
conda activate unheard
pip install -r requirements.txt
```

Two frozen pretrained components are needed and are not part of the repository; see [checkpoints/README.md](checkpoints/README.md):

| Component | Path (config key) | Source |
|-----------|-------------------|--------|
| 1D KL VAE of Make-An-Audio 2 (`AutoencoderKL1D`) | `checkpoints/vae_weights_1d.pth` (`pretrained.vae_weights`) | [VAE weights (Google Drive)](https://drive.google.com/file/d/1jN8TKfcLLvlubxE8ZwsKUtAHHBhNAw9c/view?usp=sharing) |
| BigVGAN vocoder, 16 kHz | `checkpoints/bigvgan/best_netG.pt` (`pretrained.vocoder_dir`) | [Make-An-Audio 2 release](https://drive.google.com/drive/folders/13Q9yoxrE83EahAb_7BaeawwjYE4QVGF8?usp=drive_link) |

Downloading from Xeno-Canto with the API (instead of the frozen recording list) needs a free key: `export XC_API_KEY=...` ([register](https://xeno-canto.org), key under *Account*). Evaluation additionally uses `birdnet-analyzer` (TensorFlow), `panns-inference` and `laion-clap`, all listed in `requirements.txt`.

## Quick start

```bash
# 1. Dataset 2 (Paridae): fetch the 1,515 Xeno-Canto recordings used in the paper, cut 5 s / 16 kHz clips,
#    and build the consensus tree from the BirdTree posterior sample.
bash process_data.sh

# 2. Encode the clips, train the tree-metric trait projection W, reconstruct and decode every ancestor.
bash run_asr.sh

# 3. Phylogenetic plausibility and audio quality of the generated ancestors.
bash eval.sh
```

Each launcher takes an optional config path and an optional step:

```bash
bash process_data.sh configs/paridae.yaml download,preprocess   # steps: download | preprocess | tree
bash run_asr.sh      configs/paridae.yaml generate              # stage: encode | train | generate | all
bash eval.sh         configs/paridae.yaml phylo                 # mode:  phylo | quality | all
```

The launchers wrap module CLIs that can be called directly from the repository root, with any config entry overridable on the command line:

```bash
python -m data.prepare --config config.yaml --steps all [--dry-run] [--species "Parus major"]
python -m src.run      --config config.yaml --stage all [--force] [--set asr.temperature=0.8 --set trait.dim=16]
python -m src.eval.run --config config.yaml --mode all [--run_dir runs/paridae/asr]
```

A run leaves `latents.pt` (clip latents), `trait_W.pt` + `trait_W.json` (the projection and its tree-distance correlations), `asr/ancestral_latents.pt`, `asr/decoded/wav/<node>__bm<b>.wav` (B samples per internal node, nodes named `Internal001`, ... in preorder), `asr/decoded/mel/*.png`, `asr/node_families/<node>/{ancestor,children}` for listening, and `eval/metrics.json` under `output.work_dir`.

## Repository layout

```
bird-sound-asr/
├── config.yaml                 default run: Dataset 2 (Paridae) with the paper's hyperparameters
├── configs/                    paridae.yaml, tyrannidae.yaml
├── process_data.sh             bash process_data.sh [config.yaml] [steps]
├── run_asr.sh                  bash run_asr.sh [config.yaml] [stage]
├── eval.sh                     bash eval.sh [config.yaml] [mode]
├── data/
│   ├── prepare.py              dispatcher: download -> preprocess -> tree
│   ├── download_xc.py          Xeno-Canto API v3 queries or a frozen list of recording IDs
│   ├── preprocess.py           loudest 5 s window, mono 16 kHz WAV
│   ├── build_tree.py           BirdTree species list and posterior -> consensus tree
│   ├── species/                one YAML per dataset: Xeno-Canto name, clip folder, tree tip
│   ├── frozen/                 paridae_xc_ids.csv, the recordings behind the paper's Dataset 2
│   └── trees/                  tyrannidae/ (consensus + 10,000 posterior trees + R script), paridae/ (consensus + posterior)
├── src/
│   ├── run.py                  stage driver (encode -> train -> generate)
│   ├── vae/                    AutoencoderKL1D definition, loader, log-mel transform
│   ├── vocoder/bigvgan/        BigVGAN vocoder (NVIDIA, MIT)
│   ├── phylo/                  tree IO, BM / OU / Pagel covariances, internal-node posterior
│   ├── asr/                    encode, trait projection W, anchored lift, generation, decoding
│   └── eval/                   BirdNET embeddings, phylogenetic plausibility, audio quality
└── checkpoints/                pretrained VAE and vocoder (git-ignored; see checkpoints/README.md)
```

## Configuration

One YAML file drives everything (`config.yaml` by default). Top-level groups:

| Key | Purpose |
|-----|---------|
| `dataset.{name,species,clips_dir,tree,max_clips_per_species}` | Species table, clip folder and consensus tree of the clade |
| `download.{frozen_ids,max_per_species,min_quality,min_duration,exclude_types,clip_duration,sample_rate,keep_mp3,tree_posterior,tree_backbone,tree_out}` | Xeno-Canto download, clip extraction and tree building (`process_data.sh`) |
| `pretrained.{vae_weights,vocoder_dir}` | Frozen VAE weights and BigVGAN folder |
| `trait.{dim,steps,lr,init_std,chol_eps,trim_alpha,seed}` | Trait projection $W$: $K$, Adam schedule, Cholesky $\varepsilon$, trimmed-mean fraction $\alpha$ |
| `asr.{evo_model,evo_param,nugget,n_samples,temperature,residual_gamma,anchor,seed,residual_seed,decode,save_mels,family_dirs,family_tip_examples}` | Evolutionary model (BM by default; OU and Pagel's $\lambda$ / $\delta$ available), nugget $\lambda$, $B$, $\tau$, $\gamma$, anchor rule, decoding outputs |
| `eval.{birdnet_threads,max_ref_clips,pann,clap}` | Reference clips per species and optional embedding spaces |
| `output.{work_dir,gpu}` | Run directory and GPU |

The defaults are the paper's: $K{=}20$, $\alpha{=}0.3$, $\lambda{=}10^{-3}$, $B{=}3$, $\tau{=}0.6$, $\gamma{=}0.25$, nearest-trait anchoring, 1,500 Adam steps at learning rate $10^{-2}$ with $\varepsilon{=}10^{-6}$.

## Datasets

Clips are mono 16 kHz WAV files of exactly 5 s, one folder per species under `dataset.clips_dir`; the folder-to-tip mapping lives in `data/species/<dataset>.yaml`, so Xeno-Canto (IOC) names and BirdTree tip names can differ.

| Dataset | Species | Clips | Tree | Status |
|---------|---------|-------|------|--------|
| **Dataset 1: Tyrannidae** | 21 tyrant flycatchers (9 *Empidonax*, 3 *Contopus*, 3 *Sayornis*, 3 *Tyrannus*, 2 *Myiarchus*, 1 *Myiodynastes*) | Xeno-Canto recordings trimmed by hand to 5 s in Raven Pro | BirdTree Ericson Stage 2 backbone, maximum clade credibility tree over 10,000 posterior trees (`data/trees/tyrannidae/`, built with the R script there) | Curated clips not distributed; `configs/tyrannidae.yaml` runs the pipeline on your own clips |
| **Dataset 2: Paridae** | 19 tits, chickadees and titmice (9 *Poecile*, 5 *Baeolophus*, 2 *Cyanistes*, 1 *Parus*, 1 *Periparus*, 1 *Lophophanes*) | 1,515 Xeno-Canto recordings (quality A/B, up to 80 per species), loudest 5 s window | BirdTree Hackett All Species backbone, consensus of 1,000 posterior trees (`data/trees/paridae/`) | Fully reproducible: `bash process_data.sh` |

`data/frozen/paridae_xc_ids.csv` lists the exact Xeno-Canto recording IDs that were encoded for the paper's Dataset 2; `process_data.sh` fetches them directly. Setting `download.frozen_ids: null` instead queries the API for the best-rated song and call recordings of each species. See [data/README.md](data/README.md) for the file formats and the BirdTree workflow.

## Pipeline

1. **Encode** (`src/asr/encode.py`): every clip becomes $x = \mathrm{vec}(E_{\mathrm{vae}}(a)) \in \mathbb{R}^{3120}$ (posterior mode of the frozen VAE, $20 \times 156$ latent).
2. **Trait space** (`src/asr/trait.py`): $W \in \mathbb{R}^{K \times D}$ with $WW^\top = I_K$ through the Cholesky reparametrization $W = L^{-1}A$, trained with Adam to maximize the Pearson correlation between $\|W(\bar{x}_s - \bar{x}_t)\|^2$ and the patristic distance $d_T(s,t)$ over all species pairs; species are represented by trimmed means ($\alpha$).
3. **Evolve** (`src/phylo/`, `src/asr/generate.py`): tip traits are standardized, the Gaussian posterior of every internal node under Brownian motion on the tree (nugget $\lambda$) is computed in closed form, $B$ samples are drawn at temperature $\tau$ and perturbed with the pooled within-species residual scale ($\gamma$).
4. **Lift and emit** (`src/asr/lift.py`, `src/asr/decode.py`): the anchor $x_0$ is the training clip nearest to the sampled trait, $x^\star = x_0 + W^\top(\tilde y - Wx_0)$ matches the trait exactly while keeping the anchor's nullspace component, and $V(D_{\mathrm{vae}}(x^\star))$ is written to disk.

### Evaluation

`bash eval.sh` embeds the generated ancestors and up to `eval.max_ref_clips` real clips per species with BirdNET and reports, in `eval/metrics.json`:

- **Phylogenetic plausibility**: tree-embedding Spearman correlation over internal nodes and tips, descendant affinity margin, edge monotonicity at binary nodes, nearest-train cosine distance, and the unique rate of byte-distinct waveforms.
- **Audio quality**: VAE cycle similarity, Fréchet audio distance to the real clips in BirdNET, PANNs CNN14 and CLAP embedding spaces, and the fraction of near-silent frames.

The $B$ samples of a node are averaged into one embedding for the plausibility metrics; quality metrics use the first sample of each node.

## Citation

```bibtex
@misc{xu2026generatingunheard,
      title={Generating the Unheard: Phylogeny-Guided Latent Generation for Ancestral Sound Reconstruction},
      author={Tianyi Xu and Shrinaath Narasimhan and Evan Gorstein and Santiago Perea and Yunyi Shen and Claudia Sol{\'\i}s-Lemus},
      year={2026},
      eprint={2609.15240},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2609.15240},
}
```

## Acknowledgements and license

The VAE and the BigVGAN vocoder come from [Make-An-Audio 2](https://github.com/bytedance/Make-An-Audio-2) ([BigVGAN](https://github.com/NVIDIA/BigVGAN), NVIDIA, MIT). Recordings are from [Xeno-Canto](https://xeno-canto.org) (per-recording Creative Commons licenses) and phylogenies from [BirdTree.org](https://birdtree.org) (Jetz et al., 2012). Evaluation uses [BirdNET](https://github.com/kahst/BirdNET-Analyzer), [PANNs](https://github.com/qiuqiangkong/panns_inference) and [CLAP](https://github.com/LAION-AI/CLAP). This repository is released under the MIT License, see [LICENSE](LICENSE).
