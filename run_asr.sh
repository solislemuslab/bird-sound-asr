#!/bin/bash
# run_asr.sh — ancestral sound reconstruction: encode clips with the frozen VAE -> train the tree-metric
# trait projection W -> Brownian ancestral inference, anchored inverse lift and decoding to audio.
# Usage: bash run_asr.sh [config.yaml] [stage]
#   stage = all | encode | train | generate   (default: all)
# Outputs land in <output.work_dir>: latents.pt, trait_W.pt, asr/decoded/wav/*.wav, asr/node_families/.
set -e
CONFIG=${1:-config.yaml}
STAGE=${2:-all}
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 -m src.run --config "$CONFIG" --stage "$STAGE"
