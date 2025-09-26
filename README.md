# Diffusers MPS Launcher

A unified launcher for running Stable Diffusion models using the diffusers library on Apple Silicon (MPS) with support for local Stability Matrix models.

## ⚠️ Important Limitations (as of v0.35.1)

**Local Checkpoint Support:**
- ✅ **SDXL models**: Full support for `.safetensors`/`.ckpt` files via `from_single_file()`
- ❌ **FLUX models**: Checkpoint files NOT supported - use Hugging Face model IDs only
- ❌ **Wan models**: Checkpoint files NOT supported - use Hugging Face model IDs only

The diffusers library (v0.35.1) does not yet support loading FLUX or Wan models from single checkpoint files. Only SDXL and other Stable Diffusion variants support `from_single_file()` loading.

## Quick Start

```bash
# Setup environment (first time only)
zsh setup.zsh

# Generate images
./run.zsh --model sdxl --prompt "your prompt here"
```

## Supported Models

### 🎨 SDXL (Stable Diffusion XL)
**Best for:** High-quality, detailed images at 1024x1024 resolution

#### Basic Usage
```bash
# Using default SDXL model
./run.zsh --model sdxl --prompt "a serene lake surrounded by mountains"

# Using local Stability Matrix model
./run.zsh --model sdxl --sdxl-id "sd_xl_base_1.0_0.9vae" --prompt "a beautiful landscape"

# Using community models
./run.zsh --model sdxl --sdxl-id "epicrealismXL_vxviLastfameRealism" --prompt "photorealistic portrait"
```

#### Advanced SDXL Options
```bash
# High quality with custom parameters
./run.zsh --model sdxl --prompt "detailed mountain landscape" \
  --steps 50 --guidance 8.0 --width 1024 --height 1024

# With ControlNet (canny edge detection)
./run.zsh --model sdxl --prompt "architectural building" \
  --control-image "./edge_image.png" --controlnet-id "diffusers/controlnet-canny-sdxl-1.0"

# With LoRA adapters
./run.zsh --model sdxl --prompt "anime style character" \
  --lora "path/to/anime_lora.safetensors" --lora-weight 0.8
```

#### SDXL Parameters
| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `--width` | 1024 | 512-2048 | Image width (multiples of 64) |
| `--height` | 1024 | 512-2048 | Image height (multiples of 64) |
| `--steps` | 40 | 20-100 | Denoising steps (more = better quality) |
| `--guidance` | 7.5 | 1.0-20.0 | Prompt adherence (higher = follows prompt more) |

---

### ⚡ FLUX
**Best for:** Fast generation, experimental features

**⚠️ Limitation:** Local checkpoint files not supported - use Hugging Face model IDs only

#### Basic Usage
```bash
# Using Hugging Face FLUX models (recommended)
./run.zsh --model flux --flux-id "black-forest-labs/FLUX.1-schnell" --prompt "futuristic cityscape" --steps 4

# FLUX.1-dev (higher quality, more steps)
./run.zsh --model flux --flux-id "black-forest-labs/FLUX.1-dev" --prompt "detailed artwork" --steps 20

# ❌ Local checkpoint files NOT supported yet
# ./run.zsh --model flux --flux-id "flux_dev" --prompt "test"  # This will fail
```

#### Advanced FLUX Options
```bash
# High quality FLUX generation
./run.zsh --model flux --prompt "detailed sci-fi scene" \
  --steps 30 --guidance 6.0 --width 1024 --height 768

# With LoRA
./run.zsh --model flux --prompt "cyberpunk character" \
  --lora "flux_style_lora.safetensors" --lora-weight 1.0
```

#### FLUX Parameters
| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `--width` | 1024 | 256-2048 | Image width |
| `--height` | 1024 | 256-2048 | Image height |
| `--steps` | 40 | 10-50 | Denoising steps |
| `--guidance` | 7.5 | 1.0-15.0 | Prompt guidance |

---

### 🎬 Wan TI2V (Text-to-Video)
**Best for:** Generating short video clips from text prompts

**⚠️ Limitation:** Local checkpoint files not supported - use Hugging Face model IDs only

#### Basic Usage
```bash
# Using Hugging Face Wan models (recommended)
./run.zsh --model wan-ti2v --wan-ti2v-id "Wan-AI/Wan2.2-TI2V-5B-Diffusers" --prompt "a cat walking through a garden"

# Different Wan model variants
./run.zsh --model wan-ti2v --wan-ti2v-id "Wan-AI/Wan2.1-T2V-14B-Diffusers" --prompt "ocean waves crashing" --frames 24

# ❌ Local checkpoint files NOT supported yet
# ./run.zsh --model wan-ti2v --wan-ti2v-id "wan2.2_ti2v_5B_fp16" --prompt "test"  # This will fail
```

#### Advanced Video Options
```bash
# High quality video generation
./run.zsh --model wan-ti2v --prompt "time-lapse of clouds moving" \
  --frames 49 --steps 35 --guidance 8.0 --width 512 --height 512
```

#### Wan TI2V Parameters
| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `--frames` | 49 | 16-100 | Number of video frames |
| `--width` | 1024 | 256-1024 | Video width |
| `--height` | 1024 | 256-1024 | Video height |
| `--steps` | 40 | 20-50 | Denoising steps |
| `--guidance` | 7.5 | 3.0-12.0 | Prompt guidance |

## Global Parameters

These parameters work with all models:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--prompt` | *required* | Text description of what to generate |
| `--negative-prompt` | None | What to avoid in the generation |
| `--out` | auto | Output filename (auto-generates if not specified) |
| `--steps` | 40 | Number of denoising steps |
| `--guidance` | 7.5 | Classifier-free guidance scale |

## Model Selection

### Using Local Models
Your launcher automatically searches these locations for models:
- `$STABILITY_MATRIX_MODELS/StableDiffusion/` - Stability Matrix models
- `$COMFYUI_MODELS_DIR/checkpoints/` - ComfyUI models
- `$MODEL_DIR/` - Custom model directory

### Model ID Examples
```bash
# Filename only (searches all model directories)
--sdxl-id "sd_xl_base_1.0_0.9vae"

# Relative path from model root
--sdxl-id "StableDiffusion/epicrealismXL_v22"

# Full absolute path
--sdxl-id "/Users/Shared/models/Models/StableDiffusion/model.safetensors"

# Hugging Face Hub ID (downloads if not found locally)
--sdxl-id "stabilityai/stable-diffusion-xl-base-1.0"
```

## LoRA Support

### Single LoRA
```bash
./run.zsh --model sdxl --prompt "your prompt" \
  --lora "style_lora.safetensors" --lora-weight 0.8
```

### Multiple LoRAs
```bash
./run.zsh --model sdxl --prompt "your prompt" \
  --lora "style_lora.safetensors" --lora-weight 0.8 \
  --lora "character_lora.safetensors" --lora-weight 0.6
```

## Quality Tips

### For Best Results:
1. **Use detailed prompts**: "photorealistic mountain landscape with snow-capped peaks, green forest, blue sky"
2. **Optimal resolutions**:
   - SDXL: 1024x1024, 1152x896, 896x1152
   - FLUX: 1024x1024, 1024x768, 768x1024
   - Wan TI2V: 512x512, 768x768
3. **Step counts**:
   - Quick: 20-30 steps
   - Quality: 40-50 steps
   - High quality: 50+ steps
4. **Guidance values**:
   - Creative: 5.0-7.0
   - Balanced: 7.5-9.0
   - Strict: 10.0+

### Common Issues:
- **Blurry images**: Increase steps (40-50)
- **Doesn't follow prompt**: Increase guidance (8.0-10.0)
- **Over-saturated**: Decrease guidance (5.0-6.0)
- **Artifacts**: Use negative prompts: "blurry, low quality, distorted"

## Environment Setup

### Model Paths
Edit `.env` to configure your model directories:
```bash
export STABILITY_MATRIX_MODELS="/Users/Shared/models/Models"
export COMFYUI_MODELS_DIR="/Users/Shared/models/Packages/ComfyUI/models"
export MODEL_DIR="$HOME/Models"
```

### Hardware Requirements
- **Apple Silicon Mac** (M1, M2, M3, etc.)
- **8GB+ RAM** (16GB+ recommended for SDXL)
- **20GB+ free storage** (for model cache)

## Example Workflows

### Portrait Photography
```bash
./run.zsh --model sdxl --sdxl-id "epicrealismXL_vxviLastfameRealism" \
  --prompt "professional headshot, studio lighting, sharp focus" \
  --negative-prompt "blurry, low quality" --steps 45 --guidance 8.0
```

### Landscape Art
```bash
./run.zsh --model sdxl --prompt "majestic mountain vista, golden hour lighting, detailed" \
  --width 1152 --height 896 --steps 50 --guidance 7.5
```

### Animation Frames
```bash
./run.zsh --model wan-ti2v --prompt "butterfly landing on flower, macro shot" \
  --frames 30 --steps 40 --width 768 --height 768
```

### Style Transfer with LoRA
```bash
./run.zsh --model sdxl --prompt "cyberpunk city street, neon lights" \
  --lora "cyberpunk_style.safetensors" --lora-weight 0.9 \
  --steps 45 --guidance 8.5
```

## Troubleshooting

### Model Not Found
- Check model exists in configured directories
- Use full filename with extension: `model.safetensors`
- Verify `.env` file is loaded with `./run.zsh`

### Out of Memory
- Reduce image dimensions: `--width 768 --height 768`
- Use fewer steps: `--steps 25`
- Close other applications

### Poor Quality
- Increase steps: `--steps 50`
- Adjust guidance: `--guidance 8.0`
- Use better prompts with more detail
- Try different models

### Checkpoint Loading Errors
**Error:** `"FLUX/Wan checkpoint files are not supported yet"`
- **Solution**: Use Hugging Face model IDs instead of local files
- **FLUX**: Use `black-forest-labs/FLUX.1-schnell` or `black-forest-labs/FLUX.1-dev`
- **Wan**: Use `Wan-AI/Wan2.2-TI2V-5B-Diffusers` or similar
- **Note**: This is a limitation of diffusers v0.35.1, may be fixed in future versions

### Protobuf Import Error (FLUX Models)
**Error:** `"T5Converter requires the protobuf library"`
- **Solution**: Install protobuf dependency
- **Command**: `conda install -n diffusers protobuf -y`
- **Prevention**: Run `zsh setup.zsh` to ensure all dependencies are installed

### RuntimeWarning: Invalid Value in Cast (MPS)
**Warning:** `"invalid value encountered in cast"` during image processing
- **Cause**: Floating-point precision issues on Apple Silicon (MPS)
- **Impact**: Warning only - images are generated correctly
- **Status**: Automatically handled by the launcher (warning suppressed)

### Black Images from FLUX Models (MPS)
**Issue:** FLUX generates completely black images on Apple Silicon
- **Cause**: Numerical precision issues with MPS backend
- **Solutions**:
  1. Try different prompts (some work better than others)
  2. Increase steps: `--steps 8` or `--steps 12`
  3. Use different guidance: `--guidance 3.5` or `--guidance 1.0`
  4. Try FLUX.1-dev instead of schnell
- **Workaround**: The launcher automatically applies MPS optimizations

### Out of Memory Errors (FLUX)
**Issue:** "Out of memory" or system freezing during FLUX generation
- **Cause**: FLUX models are extremely memory-intensive, even on 64GB Macs
- **Solutions** (in order of effectiveness):
  1. **Start very small**: `--width 256 --height 256` (then scale up if it works)
  2. **Use low-memory mode**: `--low-memory` (aggressive CPU offloading)
  3. **Close ALL other applications** including browsers, IDEs, etc.
  4. **Restart your Mac** to clear memory fragmentation
  5. **Use SDXL instead** - much more reliable and memory efficient

- **Realistic FLUX Expectations**:
  - **64GB Mac**: May work with 256x256, struggles with 512x512+
  - **32GB Mac**: Very difficult, try 256x256 only
  - **16GB Mac**: Not recommended for FLUX

- **Memory Usage by Resolution**:
  - `256x256`: ~8-12GB
  - `512x512`: ~15-25GB  
  - `1024x1024`: ~40GB+ (not feasible on most Macs)

For more help, check the debug output when running commands.
