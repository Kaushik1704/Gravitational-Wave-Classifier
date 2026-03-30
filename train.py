"""
train.py — GW Signal Classifier: Training Entry Point
======================================================
Supports two modes:

  1. REAL DATA  — pass --data_root pointing to your GWOSC HDF5 directory
     Expects files named: {event}_{detector}_32s.hdf5
     e.g.  GW150914_H1_32s.hdf5,  GW150914_L1_32s.hdf5

  2. DEMO MODE  — no real data needed; uses synthetic spectrograms
     python train.py --demo --epochs 10

Usage
-----
    # Real data (dual-detector)
    python train.py --data_root data/ --epochs 100 --batch_size 32

    # Real data (H1-only single-channel)
    python train.py --data_root data/ --single_det

    # Smoke test with synthetic data
    python train.py --demo --epochs 3

    # With uploaded GWOSC files (auto-detected)
    python train.py --auto_uploads
"""

import argparse, os, sys
import numpy as np
import tensorflow as tf

from dataset      import GWDataset
from gw_cnn_model import (
    build_gw_cnn, compile_model, train,
    evaluate, plot_history, plot_gradcam_grid, INPUT_SHAPE
)

CLASS_NAMES   = ["BBH", "BNS", "NSBH", "Glitch"]
UPLOADS_DIR   = "/mnt/user-data/uploads"


def parse_args():
    p = argparse.ArgumentParser(description="GW Signal Classifier — Training")
    p.add_argument("--data_root",    type=str,   default="data",
                   help="Directory containing GWOSC HDF5 files")
    p.add_argument("--cache_dir",    type=str,   default="cache")
    p.add_argument("--results",      type=str,   default="results")
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--dropout",      type=float, default=0.4)
    p.add_argument("--single_det",   action="store_true",
                   help="Use single-detector (H1-only) 1-channel input")
    p.add_argument("--no_attn",      action="store_true",
                   help="Disable spatial attention gate")
    p.add_argument("--no_gradcam",   action="store_true")
    p.add_argument("--demo",         action="store_true",
                   help="Run on synthetic demo data (no HDF5 files needed)")
    p.add_argument("--auto_uploads", action="store_true",
                   help=f"Auto-detect HDF5 files in {UPLOADS_DIR}")
    return p.parse_args()


def auto_detect_uploads():
    """Return uploads dir if GWOSC HDF5 files are present there."""
    h1 = os.path.join(UPLOADS_DIR, "GW150914_H1_32s.hdf5")
    if os.path.exists(h1):
        print(f"[AUTO] Found real GWOSC files in {UPLOADS_DIR}")
        return UPLOADS_DIR
    return None


def main():
    args = parse_args()
    os.makedirs(args.results, exist_ok=True)

    # ── Resolve data root ─────────────────────────────────────────
    data_root = args.data_root
    if args.auto_uploads or args.demo:
        detected = auto_detect_uploads()
        if detected and not args.demo:
            data_root = detected
        elif args.demo:
            data_root = "__demo__"   # triggers synthetic fallback in GWDataset

    dual_det  = not args.single_det
    channels  = 2 if dual_det else 1
    inp_shape = (128, 128, channels)

    print("\n" + "="*65)
    print(f" GW Signal Classifier — Training Run")
    print(f"   Data root     : {data_root}")
    print(f"   Input shape   : {inp_shape}")
    print(f"   Epochs        : {args.epochs}")
    print(f"   Batch size    : {args.batch_size}")
    print(f"   Attention     : {not args.no_attn}")
    print("="*65)

    # ── 1. Load dataset ───────────────────────────────────────────
    print("\n[STEP 1] Load & Preprocess Dataset")
    ds = GWDataset(
        data_root  = data_root,
        cache_dir  = args.cache_dir,
        dual_det   = dual_det
    )
    X_tr, X_val, X_te, y_tr, y_val, y_te = ds.load()
    class_weights = GWDataset.class_weights(y_tr)

    print(f"\n  X_train : {X_tr.shape}  |  y_train counts: "
          f"{dict(zip(*np.unique(y_tr, return_counts=True)))}")

    # ── 2. Build model ────────────────────────────────────────────
    print("\n[STEP 2] Build GW-ResNet-Attention Model")
    model = build_gw_cnn(
        input_shape   = inp_shape,
        dropout_rate  = args.dropout,
        use_attention = not args.no_attn
    )
    model = compile_model(model, learning_rate=args.lr)
    model.summary(line_length=110)

    total_params = model.count_params()
    print(f"\n  Total parameters : {total_params:,}")

    # ── 3. Train ──────────────────────────────────────────────────
    print("\n[STEP 3] Train")
    history = train(
        model,
        X_tr, y_tr,
        X_val, y_val,
        epochs        = args.epochs,
        batch_size    = args.batch_size,
        class_weights = class_weights
    )
    plot_history(history, save_dir=args.results)

    # ── 4. Evaluate ───────────────────────────────────────────────
    print("\n[STEP 4] Evaluate on Held-Out Test Set")
    y_pred, y_prob = evaluate(model, X_te, y_te, save_dir=args.results)

    # ── 5. Grad-CAM ───────────────────────────────────────────────
    if not args.no_gradcam:
        print("\n[STEP 5] Grad-CAM Attention Visualisation")
        # Use 'fusion_proj' for dual-det model, 'stem_conv' for single-det
        last_conv = "fusion_proj" if dual_det else "stem_conv"
        plot_gradcam_grid(
            model, X_te, y_te,
            last_conv = last_conv,
            save_path = os.path.join(args.results, "gradcam_grid.png")
        )

    # ── 6. Save model ─────────────────────────────────────────────
    save_path = os.path.join(args.results, "gw_classifier_final.keras")
    model.save(save_path)
    print(f"\n[✓] Final model saved → {save_path}")

    # ── 7. Summary ────────────────────────────────────────────────
    test_loss, test_acc, test_top2 = model.evaluate(X_te, y_te, verbose=0)
    print("\n" + "="*65)
    print(" FINAL RESULTS")
    print("="*65)
    print(f"  Test Accuracy  : {test_acc*100:.2f}%")
    print(f"  Top-2 Accuracy : {test_top2*100:.2f}%")
    print(f"  Test Loss      : {test_loss:.4f}")
    print(f"\n  Output files → {args.results}/")
    print("    ├── gw_classifier_final.keras")
    print("    ├── training_history.png")
    print("    ├── confusion_matrix.png")
    print("    ├── roc_curves.png")
    print("    └── gradcam_grid.png")
    print("="*65)


if __name__ == "__main__":
    main()
