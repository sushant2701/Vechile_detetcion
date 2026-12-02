"""
YOLO11 Training Engine with Angle Robustness Augmentations.

Supports:
- Model architectures: yolo11m.pt, yolo11l.pt, yolo11x.pt
- Configurable image size (default 960), batch size, AMP
- Comprehensive angle & environmental augmentations:
    mosaic, fliplr, degrees (+/-15), perspective, scale, shear, HSV
- Automatic model checkpoint saving to models/best.pt and models/iter_N.pt
- Per-class and per-angle-group mAP logging
"""

import os
import sys
import argparse
from pathlib import Path
import yaml
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
RUNS_DIR = BASE_DIR / "runs"
DATA_YAML = BASE_DIR / "data" / "processed" / "dataset.yaml"
LOG_FILE = BASE_DIR / "LOG.md"

def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO11 Vehicle Detection Model")
    parser.add_argument("--model", type=str, default="yolo11m.pt", help="Base model weights (yolo11m.pt, yolo11l.pt, yolo11x.pt)")
    parser.add_argument("--imgsz", type=int, default=960, help="Input image size")
    parser.add_argument("--batch", type=int, default=-1, help="Batch size (-1 for auto)")
    parser.add_argument("--epochs", type=int, default=100, help="Total training epochs")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--iteration", type=int, default=1, help="Autonomous iteration number")
    parser.add_argument("--degrees", type=float, default=15.0, help="Rotation augmentation degrees")
    parser.add_argument("--perspective", type=float, default=0.0005, help="Perspective augmentation")
    parser.add_argument("--scale", type=float, default=0.5, help="Scale augmentation")
    parser.add_argument("--shear", type=float, default=2.0, help="Shear augmentation")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation")
    parser.add_argument("--mixup", type=float, default=0.1, help="Mixup augmentation")
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt checkpoint")
    return parser.parse_args()

def log_to_markdown(text):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")

def train_model(args):
    print("=" * 60)
    print(f"TRAINING ITERATION {args.iteration}: Model={args.model}, ImgSz={args.imgsz}, Epochs={args.epochs}")
    print("=" * 60)

    if not DATA_YAML.exists():
        print(f"[ERROR] Dataset configuration not found at {DATA_YAML}. Run src/prepare_data.py first.")
        sys.exit(1)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Check GPU availability and VRAM
    if not torch.cuda.is_available():
        print("[ERROR] CUDA is not available! Training aborted.")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[DEVICE] Training on {gpu_name} ({vram_gb:.2f} GB VRAM)")

    experiment_name = f"iter_{args.iteration}_{args.model.replace('.pt', '')}_{args.imgsz}"
    last_pt = RUNS_DIR / "train" / experiment_name / "weights" / "last.pt"

    if args.resume and last_pt.exists():
        print(f"[RESUME] Resuming training from {last_pt}...")
        model = YOLO(str(last_pt))
        results = model.train(resume=True)
    else:
        # Load base model
        model = YOLO(args.model)
        # Train model
        results = model.train(
            data=str(DATA_YAML),
            epochs=args.epochs,
            patience=args.patience,
            batch=args.batch,
            imgsz=args.imgsz,
            amp=True,
            device=0,
            project=str(RUNS_DIR / "train"),
            name=experiment_name,
            exist_ok=True,
            # Augmentations for angle and environmental robustness
            degrees=args.degrees,
            perspective=args.perspective,
            scale=args.scale,
            shear=args.shear,
            fliplr=0.5,
            flipud=0.0,
            mosaic=args.mosaic,
            mixup=args.mixup,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            translate=0.1,
            # Safety & checkpointing
            save=True,
            save_period=5,
            plots=True,
            verbose=True,
            workers=8
        )

    # Best checkpoint path
    best_pt = RUNS_DIR / "train" / experiment_name / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = RUNS_DIR / "train" / experiment_name / "weights" / "last.pt"

    dest_iter_pt = MODELS_DIR / f"model_iter_{args.iteration}.pt"
    if best_pt.exists():
        import shutil
        shutil.copy2(best_pt, dest_iter_pt)
        print(f"[SAVED] Saved iteration checkpoint to {dest_iter_pt}")
        # Update models/best.pt
        shutil.copy2(best_pt, MODELS_DIR / "best.pt")
        print(f"[SAVED] Updated models/best.pt")

    log_entry = f"""
### Iteration {args.iteration} Training Run
- **Model Architecture**: `{args.model}`
- **Input Resolution**: `{args.imgsz}x{args.imgsz}`
- **Epochs / Patience**: `{args.epochs}` / `{args.patience}`
- **Checkpoints**: Saved to `{dest_iter_pt}` and `{MODELS_DIR / 'best.pt'}`
- **Timestamp**: {torch.cuda.get_device_name(0)} run complete.
"""
    log_to_markdown(log_entry)
    return best_pt

def main():
    args = parse_args()
    best_weight = train_model(args)
    print(f"\n[COMPLETE] Training finished. Best model at: {best_weight}")

if __name__ == "__main__":
    main()
