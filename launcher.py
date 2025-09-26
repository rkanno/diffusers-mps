#!/usr/bin/env python3
import os, argparse, pathlib, sys
from typing import Optional, List
from PIL import Image
import warnings
import numpy as np

import torch
import diffusers
from diffusers import (
    AutoPipelineForText2Image,
    DiffusionPipeline,
    StableDiffusionXLPipeline,
    StableDiffusionXLControlNetPipeline, 
    ControlNetModel,
    WanPipeline
)
from huggingface_hub import snapshot_download, repo_exists
from huggingface_hub.utils import HfHubHTTPError

# ---------- Model path resolution ----------
def _env_model_roots() -> List[pathlib.Path]:
    envs = [
        os.getenv("MODEL_DIR"),
        os.getenv("COMFYUI_MODELS_DIR"),
        os.getenv("STABILITY_MATRIX_MODELS"),
    ]
    # common fallbacks—adjust if you keep models elsewhere
    envs += [
        os.path.expanduser("~/Models"),
        os.path.expanduser("~/stability-matrix/models"),
        os.path.expanduser("~/ComfyUI/models"),
    ]
    roots = []
    for e in envs:
        if e and pathlib.Path(e).exists():
            roots.append(pathlib.Path(e))
    return list(dict.fromkeys(roots))  # unique, preserve order

def resolve_model(name_or_id: str) -> str:
    """
    If 'name_or_id' exists under any known MODEL_DIR root, return that path.
    Otherwise return the original string (treated as Hub repo ID).
    """
    p = pathlib.Path(name_or_id)
    if p.exists():
        print(f"[DEBUG] Found absolute path: {p}")
        return str(p)

    # try typical subfolders: checkpoints, diffusers, unet, etc.
    roots = _env_model_roots()
    print(f"[DEBUG] Model roots: {roots}")
    print(f"[DEBUG] Looking for: {name_or_id}")
    
    for root in roots:
        for sub in ["", "checkpoints", "diffusers", "sdxl", "flux", "wan", "text2video", "StableDiffusion", "DiffusionModels"]:
            # Try exact name
            cand = root / sub / name_or_id
            if cand.exists():
                print(f"[DEBUG] Found model at: {cand}")
                return str(cand)
            
            # Try with .safetensors extension
            cand_safe = root / sub / f"{name_or_id}.safetensors"
            if cand_safe.exists():
                print(f"[DEBUG] Found model at: {cand_safe}")
                return str(cand_safe)
            
            # Try with .ckpt extension
            cand_ckpt = root / sub / f"{name_or_id}.ckpt"
            if cand_ckpt.exists():
                print(f"[DEBUG] Found model at: {cand_ckpt}")
                return str(cand_ckpt)
    
    print(f"[DEBUG] No local model found, using Hub ID: {name_or_id}")
    return name_or_id  # likely a Hub ID

def to_mps_dtype():
    # MPS prefers float16 for speed; fall back gracefully
    return torch.float16 if torch.backends.mps.is_available() else torch.float32

def safe_image_save(image, output_path):
    """Safely save image with proper handling of MPS precision issues."""
    # Suppress the specific RuntimeWarning about invalid values in cast
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid value encountered in cast")
        
        # Convert to numpy array for analysis
        img_array = np.array(image)
        
        # Check for common issues
        if np.any(np.isnan(img_array)) or np.any(np.isinf(img_array)):
            print("[WARN] Image contains invalid values (NaN/inf), fixing...")
            img_array = np.nan_to_num(img_array, nan=0.5, posinf=1.0, neginf=0.0)
            img_array = np.clip(img_array, 0.0, 1.0)
            image = Image.fromarray((img_array * 255).astype(np.uint8))
        
        # Check if image is completely black (common MPS issue)
        img_mean = np.mean(img_array)
        img_max = np.max(img_array)
        
        if img_max == 0.0:
            print(f"[ERROR] Generated image is completely black!")
            print(f"[INFO] This is a known MPS issue with FLUX models")
            print(f"[INFO] Try: using CPU instead, different prompt, or different steps")
        elif img_mean < 0.01:
            print(f"[WARN] Generated image is very dark (mean: {img_mean:.4f})")
        else:
            print(f"[INFO] Image stats - mean: {img_mean:.4f}, max: {img_max:.4f}")
        
        image.save(output_path)
        print(f"[OK] saved {output_path}")

# ---------- Hugging Face cache helpers ----------
def check_hf_cache(model_id: str) -> bool:
    """Check if a Hugging Face model is already cached locally."""
    cache_dir = pathlib.Path.home() / ".cache" / "huggingface" / "hub"
    # Convert model ID to cache directory format: "models--org--model"
    cache_name = f"models--{model_id.replace('/', '--')}"
    cache_path = cache_dir / cache_name
    
    if cache_path.exists():
        # Check if it has actual model files (not just empty directory)
        model_files = list(cache_path.rglob("*.safetensors")) + list(cache_path.rglob("*.bin"))
        return len(model_files) > 0
    return False

def prompt_download_hf_model(model_id: str, model_type: str, suggested_models: List[str]) -> str:
    """Prompt user to download a Hugging Face model and return the selected model ID."""
    print(f"\n[INFO] Checking Hugging Face cache for {model_type} models...")
    
    # Check which suggested models are already cached
    cached_models = []
    uncached_models = []
    
    for model in suggested_models:
        if check_hf_cache(model):
            cached_models.append(model)
            print(f"[✓] {model} - Already cached")
        else:
            uncached_models.append(model)
            print(f"[○] {model} - Not cached (will download)")
    
    if cached_models:
        print(f"\n[INFO] Found {len(cached_models)} cached {model_type} model(s)")
        print(f"[INFO] Recommend using: {cached_models[0]}")
        
        response = input(f"\nUse cached model '{cached_models[0]}'? [Y/n]: ").strip().lower()
        if response in ['', 'y', 'yes']:
            return cached_models[0]
    
    if uncached_models:
        print(f"\n[INFO] Available {model_type} models to download:")
        for i, model in enumerate(uncached_models, 1):
            print(f"  {i}. {model}")
        
        print(f"\n[WARNING] Downloads are large (~10-25GB) and may take 30+ minutes")
        response = input(f"Download a {model_type} model? [y/N]: ").strip().lower()
        
        if response in ['y', 'yes']:
            if len(uncached_models) == 1:
                return uncached_models[0]
            else:
                while True:
                    try:
                        choice = input(f"Select model (1-{len(uncached_models)}): ").strip()
                        idx = int(choice) - 1
                        if 0 <= idx < len(uncached_models):
                            return uncached_models[idx]
                        else:
                            print(f"Please enter a number between 1 and {len(uncached_models)}")
                    except ValueError:
                        print("Please enter a valid number")
    
    print(f"[INFO] No {model_type} model selected. Exiting.")
    raise SystemExit("No model selected")

# ---------- LoRA helpers ----------
def load_loras(pipe, loras: List[str], weights: List[float]):
    if not loras:
        return
    for idx, l in enumerate(loras):
        w = weights[idx] if idx < len(weights) else 1.0
        adapter = f"lora_{idx}"
        path = resolve_model(l)
        try:
            pipe.load_lora_weights(path, adapter_name=adapter, weight=w)
            print(f"[LoRA] loaded {path} (weight={w})")
        except Exception as e:
            print(f"[WARN] Failed to load LoRA {path}: {e}", file=sys.stderr)

# ---------- Control image helper ----------
def load_image(path: Optional[str]) -> Optional[Image.Image]:
    if not path:
        return None
    return Image.open(path).convert("RGB")

# ---------- Pipelines ----------
def run_sdxl(args):
    # With optional ControlNet (canny) and LoRAs
    model_path = resolve_model(args.sdxl_id)
    
    controlnet = None
    if args.control_image:
        cn_id = resolve_model(args.controlnet_id or "diffusers/controlnet-canny-sdxl-1.0")
        controlnet = ControlNetModel.from_pretrained(cn_id, torch_dtype=to_mps_dtype())
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            model_path, controlnet=controlnet, torch_dtype=to_mps_dtype()
        )
    else:
        # Check if it's a single checkpoint file or diffusers format
        if model_path.endswith(('.safetensors', '.ckpt')):
            print(f"[INFO] Loading checkpoint file: {model_path}")
            print(f"[INFO] Note: First run will download tokenizer/scheduler components (~50MB)")
            print(f"[INFO] These will be cached for future runs")
            
            try:
                # Try loading as SDXL checkpoint with explicit config
                pipe = StableDiffusionXLPipeline.from_single_file(
                    model_path, 
                    torch_dtype=to_mps_dtype(),
                    use_safetensors=True,
                    config="stabilityai/stable-diffusion-xl-base-1.0",
                    original_config_file=None
                )
                print(f"[INFO] Successfully loaded as SDXL model")
            except Exception as e:
                print(f"[WARN] Failed to load as SDXL: {e}")
                print(f"[INFO] Trying alternative loading method...")
                # Fallback to auto-detection
                pipe = StableDiffusionXLPipeline.from_single_file(
                    model_path, 
                    torch_dtype=to_mps_dtype(),
                    use_safetensors=True
                )
        else:
            print(f"[INFO] Loading diffusers format: {model_path}")
            pipe = AutoPipelineForText2Image.from_pretrained(
                model_path, torch_dtype=to_mps_dtype(), local_files_only=True
            )

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    pipe = pipe.to(device)

    load_loras(pipe, args.lora or [], args.lora_weight or [])

    image = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        height=args.height, width=args.width,
        image=load_image(args.control_image) if args.control_image else None
    ).images[0]

    out = pathlib.Path(args.out or "sdxl_out.png")
    safe_image_save(image, out)

def run_flux(args):
    model_path = resolve_model(args.flux_id)
    
    # FLUX models only support diffusers format loading as of diffusers 0.35.1
    # Single checkpoint files (.safetensors/.ckpt) are not supported via from_single_file()
    if model_path.endswith(('.safetensors', '.ckpt')):
        print(f"[ERROR] FLUX checkpoint files are not supported yet in diffusers v{diffusers.__version__}")
        print(f"[INFO] Found local checkpoint: {model_path}")
        
        # Suggest Hugging Face alternatives and check cache
        suggested_models = [
            "black-forest-labs/FLUX.1-schnell",  # Faster, fewer steps
            "black-forest-labs/FLUX.1-dev"       # Higher quality
        ]
        
        try:
            selected_model = prompt_download_hf_model(args.flux_id, "FLUX", suggested_models)
            print(f"[INFO] Using Hugging Face model: {selected_model}")
            model_path = selected_model
        except (KeyboardInterrupt, EOFError):
            print("\n[INFO] Operation cancelled by user")
            raise SystemExit("User cancelled")
    
    print(f"[INFO] Loading FLUX diffusers format: {model_path}")
    try:
        pipe = DiffusionPipeline.from_pretrained(
            model_path, torch_dtype=to_mps_dtype(), variant="fp16"
        )
    except ValueError:
        # Fallback without variant if fp16 not available
        pipe = DiffusionPipeline.from_pretrained(
            model_path, torch_dtype=to_mps_dtype()
        )

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    pipe = pipe.to(device)
    
    # FLUX MPS optimizations to prevent black images and reduce memory usage
    if device == "mps":
        print("[INFO] Applying MPS optimizations for FLUX")
        print("[INFO] FLUX models are very memory-intensive (~20GB+ VRAM)")
        
        # Memory management for MPS
        try:
            # Always enable attention slicing
            pipe.enable_attention_slicing(1)  # Most aggressive slicing
            
            if args.low_memory:
                print("[INFO] Low-memory mode enabled - using CPU offloading")
                pipe.enable_sequential_cpu_offload()  # Most aggressive - keeps only active component on GPU
            else:
                pipe.enable_model_cpu_offload()   # Less aggressive - keeps pipeline on GPU
                
            print("[INFO] Enabled memory optimizations")
        except Exception as e:
            print(f"[WARN] Some optimizations failed: {e}")
        
        # Use CPU generator for stability and lower memory
        generator = torch.Generator(device="cpu").manual_seed(42)
        
        # Force garbage collection
        import gc
        gc.collect()
        if hasattr(torch.mps, 'empty_cache'):
            torch.mps.empty_cache()
            
    else:
        generator = None

    load_loras(pipe, args.lora or [], args.lora_weight or [])

    # FLUX generation with MPS-specific parameters
    with torch.inference_mode():
        image = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            height=args.height, width=args.width,
            generator=generator
        ).images[0]

    out = pathlib.Path(args.out or "flux_out.png")
    safe_image_save(image, out)

def run_wan_ti2v(args):
    model_path = resolve_model(args.wan_ti2v_id)
    
    # Wan models only support diffusers format loading as of diffusers 0.35.1
    # Single checkpoint files (.safetensors/.ckpt) are not supported via from_single_file()
    if model_path.endswith(('.safetensors', '.ckpt')):
        print(f"[ERROR] Wan checkpoint files are not supported yet in diffusers v{diffusers.__version__}")
        print(f"[INFO] Found local checkpoint: {model_path}")
        
        # Suggest Hugging Face alternatives and check cache
        suggested_models = [
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",   # Smaller, faster
            "Wan-AI/Wan2.1-T2V-14B-Diffusers",   # Larger, higher quality
            "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"   # Smallest, fastest
        ]
        
        try:
            selected_model = prompt_download_hf_model(args.wan_ti2v_id, "Wan", suggested_models)
            print(f"[INFO] Using Hugging Face model: {selected_model}")
            model_path = selected_model
        except (KeyboardInterrupt, EOFError):
            print("\n[INFO] Operation cancelled by user")
            raise SystemExit("User cancelled")
    
    print(f"[INFO] Loading Wan diffusers format: {model_path}")
    pipe = WanPipeline.from_pretrained(
        model_path, torch_dtype=to_mps_dtype()
    )

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    pipe = pipe.to(device)

    out_video = pipe(
        prompt=args.prompt,
        num_frames=args.frames,
        height=args.height, width=args.width,
        guidance_scale=args.guidance,
        num_inference_steps=args.steps
    )

    frames = out_video.frames[0]
    out = pathlib.Path(args.out or "wan_out.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=1000//24, loop=0)
    print(f"[OK] saved {out} ({len(frames)} frames)")

# ---------- CLI ----------
def parse_args():
    d = argparse.ArgumentParser(description="Unified Diffusers launcher (MPS-friendly)")
    d.add_argument("--model", choices=["sdxl", "flux", "wan-ti2v"], required=True)
    d.add_argument("--prompt", required=True)
    d.add_argument("--negative-prompt", default=None)
    d.add_argument("--height", type=int, default=1024)
    d.add_argument("--width", type=int, default=1024)
    d.add_argument("--steps", type=int, default=40)
    d.add_argument("--guidance", type=float, default=7.5)
    d.add_argument("--out", default=None)

    # model IDs (can be local folders under MODEL_DIR or HF Hub IDs)
    d.add_argument("--sdxl-id", default="stabilityai/stable-diffusion-xl-base-1.0")
    d.add_argument("--flux-id", default="black-forest-labs/FLUX.1-schnell", help="FLUX model name or path")
    d.add_argument("--wan-ti2v-id", default="Wan-AI/Wan2.2-TI2V-5B-Diffusers", help="Wan TI2V model name or path")
    d.add_argument("--low-memory", action="store_true", help="Enable low-memory mode (slower but uses less RAM)")
    d.add_argument("--lora", action="append", help="Path or repo to a LoRA (repeatable)")
    d.add_argument("--lora-weight", action="append", type=float, help="LoRA weight(s)")

    # Optional ControlNet (SDXL only)
    d.add_argument("--control-image", help="Path to canny edge image for ControlNet")

    # Wan video
    d.add_argument("--frames", type=int, default=49, help="Frames for Wan TI2V")
    return d.parse_args()

def main():
    args = parse_args()
    print(f"[INFO] Using device: {'mps' if torch.backends.mps.is_available() else 'cpu'}")
    if args.model == "sdxl":
        run_sdxl(args)
    elif args.model == "flux":
        run_flux(args)
    elif args.model == "wan-ti2v":
        run_wan_ti2v(args)
    else:
        raise SystemExit("Unknown model")

if __name__ == "__main__":
    main()
