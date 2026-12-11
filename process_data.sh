#!/bin/bash
# process_data.sh — build a dataset: download Xeno-Canto recordings for the species table (the frozen
# recording list when the config names one, otherwise the API with XC_API_KEY), cut them to 5 s / 16 kHz
# mono clips under dataset.clips_dir, and build the consensus tree from a BirdTree posterior sample.
# Usage: bash process_data.sh [config.yaml] [steps]
#   steps = all | comma-separated subset of download,preprocess,tree   (default: all)
set -e
CONFIG=${1:-config.yaml}
STEPS=${2:-all}
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 -m data.prepare --config "$CONFIG" --steps "$STEPS"
