#!/usr/bin/env zsh
# Bootstrap: create env from env.yml and log in to Hugging Face (for gated models)

emulate -L zsh
set -euo pipefail

# Where is conda?
if ! command -v conda >/dev/null 2>&1; then
  echo "Conda not found. Install Miniconda or Mambaforge first." >&2
  exit 1
fi

# Ensure conda in this shell
eval "$(conda shell.zsh hook)"

# Create env if it doesn't exist
ENV_NAME="diffusers"
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "[+] Creating env $ENV_NAME from env.yml"
  conda env create -f env.yml
else
  echo "[i] Env $ENV_NAME already exists; updating packages"
  conda activate "$ENV_NAME"
  pip install -U torch torchvision diffusers transformers accelerate safetensors sentencepiece huggingface_hub
  conda install protobuf -y
fi

# Deactivate current environment if active, then activate diffusers env
if [[ -n "$CONDA_DEFAULT_ENV" ]] && [[ "$CONDA_DEFAULT_ENV" != "$ENV_NAME" ]]; then
  echo "[i] Deactivating current environment: $CONDA_DEFAULT_ENV"
  conda deactivate
fi

conda activate "$ENV_NAME"

# Optional: login (needed once for FLUX / Wan if gated)
# Check if already authenticated via token or previous login
if ! huggingface-cli whoami >/dev/null 2>&1; then
  # Check for existing token in environment or common locations
  if [[ -n "$HF_TOKEN" ]] || [[ -n "$HUGGING_FACE_HUB_TOKEN" ]]; then
    echo "[i] Found HuggingFace token in environment variables"
  elif [[ -f "$HOME/.cache/huggingface/token" ]]; then
    echo "[i] Found existing HuggingFace token file"
  elif [[ -f "$HOME/.huggingface/token" ]]; then
    echo "[i] Found existing HuggingFace token file"
  else
    echo "[+] Logging in to Hugging Face (press Enter to open a browser token prompt if needed)"
    huggingface-cli login
  fi
else
  echo "[i] Already logged in to Hugging Face"
fi

echo "[OK] Setup complete. To run: ./run.zsh --model sdxl --prompt '...' --out out.png"
