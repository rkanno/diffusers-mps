#!/usr/bin/env zsh
# zsh wrapper for launcher.py

emulate -L zsh
set -euo pipefail

# Load env vars if present (MODEL_DIR, etc.)
if [[ -f ".env" ]]; then
  set -a
  source .env
  set +a
fi

# Pick the Python from the active conda env (recommended)
# If you want to pin to a specific env, uncomment and set:
# export CONDA_BASE="$HOME/miniconda3"   # or conda install location
# source "$CONDA_BASE/etc/profile.d/conda.sh"
# conda activate difflab-mps

python launcher.py "$@"

