#!/bin/bash
# eval.sh — evaluate the generated ancestral audio of a run: phylogenetic plausibility in BirdNET space
# (tree-embedding correlation, descendant affinity margin, edge monotonicity, nearest-train distance,
# unique rate) and audio quality (cycle similarity, FAD-BirdNET / PANNs / CLAP, silence).
# Usage: bash eval.sh [config.yaml] [mode]
#   mode = all | phylo | quality   (default: all)
# Results land in <output.work_dir>/eval/metrics.json.
set -e
CONFIG=${1:-config.yaml}
MODE=${2:-all}
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 -m src.eval.run --config "$CONFIG" --mode "$MODE"
