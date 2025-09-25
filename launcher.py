#!/usr/bin/env python3
import os, argparse, pathlib, sys
from typing import Optional, List
from PIL import Image

import torch
from diffusers import (
    AutoPipelineForText2Image,
    DiffusionPipeline,
    StableDiffusionXLPipeline,
    StableDiffusionXLControlNetPipeline, 
    ControlNetModel,
    WanPipeline
)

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
    image.save(out)
    print(f"[OK] saved {out}")

def run_flux(args):
    model_path = resolve_model(args.flux_id)
    
    # Check if it's a single checkpoint file or diffusers format
    if model_path.endswith(('.safetensors', '.ckpt')):
        print(f"[INFO] Loading FLUX checkpoint file: {model_path}")
        print(f"[INFO] Note: First run will download FLUX components")
        
        try:
            # Try loading as FLUX checkpoint
            pipe = DiffusionPipeline.from_single_file(
                model_path, 
                torch_dtype=to_mps_dtype(),
                use_safetensors=True
            )
            print(f"[INFO] Successfully loaded FLUX model")
        except Exception as e:
            print(f"[WARN] Failed to load as FLUX: {e}")
            print(f"[INFO] Trying alternative loading method...")
            # Fallback to standard loading
            pipe = DiffusionPipeline.from_pretrained(
                model_path, torch_dtype=to_mps_dtype()
            )
    else:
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

    load_loras(pipe, args.lora or [], args.lora_weight or [])

    image = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        height=args.height, width=args.width
    ).images[0]

    out = pathlib.Path(args.out or "flux_out.png")
    image.save(out)
    print(f"[OK] saved {out}")

def run_wan_ti2v(args):
    model_path = resolve_model(args.wan_ti2v_id)
    
    # Check if it's a single checkpoint file or diffusers format
    if model_path.endswith(('.safetensors', '.ckpt')):
        print(f"[INFO] Loading Wan checkpoint file: {model_path}")
        print(f"[INFO] Note: First run will download Wan components")
        
        try:
            # Try loading as Wan checkpoint
            pipe = WanPipeline.from_single_file(
                model_path, 
                torch_dtype=to_mps_dtype(),
                use_safetensors=True
            )
            print(f"[INFO] Successfully loaded Wan model")
        except Exception as e:
            print(f"[WARN] Failed to load as Wan checkpoint: {e}")
            print(f"[INFO] Trying standard loading method...")
            # Fallback to standard loading
            pipe = WanPipeline.from_pretrained(
                model_path, torch_dtype=to_mps_dtype()
            )
    else:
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
    d.add_argument("--flux-id", default="black-forest-labs/FLUX.1-dev")
    d.add_argument("--wan-ti2v-id", default="Wan-AI/Wan2.2-TI2V-5B-Diffusers")

    # Optional LoRAs (repeatable)
    d.add_argument("--lora", action="append", help="Path or repo to a LoRA (repeatable)")
    d.add_argument("--lora-weight", action="append", type=float, help="LoRA weight(s)")

    # Optional ControlNet (SDXL only)
    d.add_argument("--control-image", help="Path to canny edge image for ControlNet")
    d.add_argument("--controlnet-id", help="ControlNet canny model ID/path")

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
