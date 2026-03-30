"""
dataset.py — GW Dataset Builder
================================
Assembles balanced train/val/test splits from:
  - Real GWOSC HDF5 files (O1/O2/O3 events)
  - Synthetic injections (BBH/BNS/NSBH waveforms into noise)
  - Instrumental glitch segments

Catalogue is grounded in real GWOSC file structure:
    strain/Strain.attrs["Xstart"]   — GPS start (int64)
    strain/Strain.attrs["Xspacing"] — 0.000244140625 (= 1/4096)
    quality/simple/DQmask           — uint32 (32,), 127 = all clear
    quality/injections/Injmask      — uint32 (32,)

Dual-detector output: (128, 128, 2) float32  — H1 + L1 stacked
Single-detector fallback: (128, 128, 1) float32

Usage
-----
    from dataset import GWDataset
    ds = GWDataset(data_root="data/")
    X_tr, X_val, X_te, y_tr, y_val, y_te = ds.load()
    cw = GWDataset.class_weights(y_tr)
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from preprocessing import (
    preprocess_dual, preprocess_single,
    load_gwosc_hdf5, preprocess_detector,
    IMG_H, IMG_W
)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

CLASS_NAMES = ["BBH", "BNS", "NSBH", "Glitch"]
NUM_CLASSES = 4
SEED        = 42

# ── GWOSC O1/O2/O3 catalogue ─────────────────────────────────────────
# Merger GPS times from GWTC-1, GWTC-2, GWTC-3 catalogues.
# File naming convention:  {event}_{detector}_32s.hdf5
#   (same layout as GW150914_H1_32s.hdf5 confirmed on disk)
#
# label:  0=BBH, 1=BNS, 2=NSBH, 3=Glitch

GWOSC_CATALOGUE = {
    # ── O1 ──────────────────────────────────────────────
    "GW150914": {
        "h1_file" : "GW150914_H1_32s.hdf5",
        "l1_file" : "GW150914_L1_32s.hdf5",
        "t_merge" : 1126259462.4,
        "label"   : 0,   # BBH  36+29 M☉, GWOSC verified
    },
    "GW151226": {
        "h1_file" : "GW151226_H1_32s.hdf5",
        "l1_file" : "GW151226_L1_32s.hdf5",
        "t_merge" : 1135136350.6,
        "label"   : 0,   # BBH
    },
    # ── O2 ──────────────────────────────────────────────
    "GW170814": {
        "h1_file" : "GW170814_H1_32s.hdf5",
        "l1_file" : "GW170814_L1_32s.hdf5",
        "t_merge" : 1186741861.5,
        "label"   : 0,   # BBH (3-detector, V1 also available)
    },
    "GW170817": {
        "h1_file" : "GW170817_H1_4096Hz.hdf5",
        "l1_file" : "GW170817_L1_4096Hz.hdf5",
        "t_merge" : 1187008882.4,
        "label"   : 1,   # BNS ⭐ the kilonova event
    },
    # ── O3 ──────────────────────────────────────────────
    "GW190425": {
        "h1_file" : "GW190425_H1_32s.hdf5",
        "l1_file" : "GW190425_L1_32s.hdf5",
        "t_merge" : 1240215503.0,
        "label"   : 1,   # BNS
    },
    "GW190814": {
        "h1_file" : "GW190814_H1_32s.hdf5",
        "l1_file" : "GW190814_L1_32s.hdf5",
        "t_merge" : 1249852257.0,
        "label"   : 2,   # NSBH (2.6 M☉ secondary)
    },
    "GW200105": {
        "h1_file" : "GW200105_H1_32s.hdf5",
        "l1_file" : "GW200105_L1_32s.hdf5",
        "t_merge" : 1262276512.0,
        "label"   : 2,   # NSBH
    },
    "GW200115": {
        "h1_file" : "GW200115_H1_32s.hdf5",
        "l1_file" : "GW200115_L1_32s.hdf5",
        "t_merge" : 1263168471.0,
        "label"   : 2,   # NSBH
    },
}


# ─────────────────────────────────────────────
# DATASET MANAGER
# ─────────────────────────────────────────────

class GWDataset:
    """
    Builds and caches the GW classifier dataset.

    Parameters
    ----------
    data_root  : directory with GWOSC HDF5 files
    cache_dir  : directory to save/load preprocessed .npy arrays
    val_frac   : fraction of data for validation (default 0.15)
    test_frac  : fraction of data for test set   (default 0.15)
    dual_det   : use H1+L1 dual-channel (True) or H1-only (False)
    """

    def __init__(self, data_root="data", cache_dir="cache",
                 val_frac=0.15, test_frac=0.15, dual_det=True):
        self.data_root = data_root
        self.cache_dir = cache_dir
        self.val_frac  = val_frac
        self.test_frac = test_frac
        self.dual_det  = dual_det
        self.channels  = 2 if dual_det else 1
        os.makedirs(cache_dir, exist_ok=True)

    # ── Public API ──────────────────────────────────────────────────

    def load(self):
        """
        Load or build the full dataset.

        Returns
        -------
        X_train, X_val, X_test : (N, 128, 128, C) float32
        y_train, y_val, y_test : (N,) int32
        """
        tag     = "dual" if self.dual_det else "single"
        cache_X = os.path.join(self.cache_dir, f"X_all_{tag}.npy")
        cache_y = os.path.join(self.cache_dir, f"y_all_{tag}.npy")

        if os.path.exists(cache_X) and os.path.exists(cache_y):
            print(f"[CACHE] Loading from {self.cache_dir} …")
            X = np.load(cache_X)
            y = np.load(cache_y)
        else:
            print("[BUILD] Preprocessing dataset from scratch …")
            X, y = self._build()
            np.save(cache_X, X)
            np.save(cache_y, y)
            print(f"[CACHE] Saved: {cache_X},  {cache_y}")

        self._print_summary(y)
        return self._split(X, y)

    @staticmethod
    def class_weights(y_train: np.ndarray) -> dict:
        """
        Inverse-frequency weights to handle BBH/BNS/NSBH imbalance.
        Handles case where not all 4 classes may be in training set.
        """
        present_classes = np.unique(y_train)
        weights = compute_class_weight(
            "balanced", classes=present_classes, y=y_train
        )
        # Build full weight dict — assign max weight to missing classes
        max_w = float(weights.max()) if len(weights) > 0 else 1.0
        cw = {}
        for i in range(NUM_CLASSES):
            idx = np.where(present_classes == i)[0]
            cw[i] = float(weights[idx[0]]) if len(idx) > 0 else max_w
        print("\nClass weights:")
        for i, n in enumerate(CLASS_NAMES):
            print(f"  {n:8s} → {cw[i]:.4f}")
        return cw

    # ── Build pipeline ──────────────────────────────────────────────

    def _build(self):
        specs, labels = [], []

        # 1. Real GWOSC events
        n_real = self._load_real_events(specs, labels)
        print(f"  Real GWOSC events loaded: {n_real}")

        # 2. Synthetic waveform injections (npz files)
        n_syn = self._load_synthetic(specs, labels)
        print(f"  Synthetic injections loaded: {n_syn}")

        # 3. Glitch segments
        n_gl = self._load_glitches(specs, labels)
        print(f"  Glitch segments loaded: {n_gl}")

        # 4. Fallback / augment: generate synthetic data for missing classes
        if len(specs) == 0:
            print("\n[WARN] No real data found — generating synthetic demo dataset")
            return self._synthetic_demo(n_per_class=500)

        # Check which classes are covered
        present = set(labels)
        missing = set(range(NUM_CLASSES)) - present
        if missing:
            print(f"\n[AUGMENT] Missing classes {[CLASS_NAMES[c] for c in sorted(missing)]}")
            print(f"          Augmenting with synthetic data …")
            # Generate synthetic samples for ALL classes to balance the dataset
            X_syn, y_syn = self._synthetic_demo(n_per_class=200)
            X_real = np.array(specs, dtype="float32")
            y_real = np.array(labels, dtype="int32")
            # Augment real data: tile each real sample to ~200 copies with noise
            rng = np.random.default_rng(SEED)
            X_aug, y_aug = [], []
            for i in range(len(X_real)):
                n_copies = 200  # match synthetic count per class
                for _ in range(n_copies):
                    noisy = X_real[i] + rng.normal(0, 0.02, X_real[i].shape).astype("float32")
                    noisy = np.clip(noisy, 0, 1)
                    X_aug.append(noisy)
                    y_aug.append(y_real[i])
            X_aug = np.array(X_aug, dtype="float32")
            y_aug = np.array(y_aug, dtype="int32")
            # Combine: augmented real + synthetic
            X = np.concatenate([X_aug, X_syn], axis=0)
            y = np.concatenate([y_aug, y_syn], axis=0)
            print(f"  Total after augmentation: {len(y)} samples")
            return X, y

        X = np.array(specs,  dtype="float32")
        y = np.array(labels, dtype="int32")
        return X, y

    def _load_real_events(self, specs, labels):
        n = 0
        for name, meta in GWOSC_CATALOGUE.items():
            h1p = os.path.join(self.data_root, meta["h1_file"])
            l1p = os.path.join(self.data_root, meta["l1_file"])

            try:
                if self.dual_det and os.path.exists(h1p) and os.path.exists(l1p):
                    sp = preprocess_dual(h1p, l1p, meta["t_merge"], require_dq=True)
                    # sp shape: (128, 128, 2)
                elif os.path.exists(h1p):
                    sp = preprocess_single(h1p, meta["t_merge"], require_dq=True)
                    if self.dual_det:
                        # Pad missing L1 channel with zeros
                        sp = np.concatenate([sp, np.zeros_like(sp)], axis=-1)
                else:
                    continue

                specs.append(sp)
                labels.append(meta["label"])
                n += 1
                print(f"    [OK] {name:12s}  label={CLASS_NAMES[meta['label']]}")

            except Exception as e:
                print(f"    [SKIP] {name}: {e}")
        return n

    def _load_synthetic(self, specs, labels):
        """Load pre-generated synthetic injection .npz files.

        Expected .npz keys:
            spec   : (128, 128) or (128, 128, C) float32
            label  : int (0–3)
        """
        syn_dir = os.path.join(self.data_root, "synthetic")
        if not os.path.isdir(syn_dir):
            return 0
        n = 0
        for fname in sorted(os.listdir(syn_dir)):
            if not fname.endswith(".npz"):
                continue
            try:
                d   = np.load(os.path.join(syn_dir, fname), allow_pickle=True)
                sp  = d["spec"].astype("float32")
                lbl = int(d["label"])
                # Ensure correct channel dim
                if sp.ndim == 2:
                    sp = sp[:, :, np.newaxis]
                if self.dual_det and sp.shape[-1] == 1:
                    sp = np.concatenate([sp, np.zeros_like(sp)], axis=-1)
                specs.append(sp); labels.append(lbl); n += 1
            except Exception as e:
                print(f"    [SKIP] {fname}: {e}")
        return n

    def _load_glitches(self, specs, labels):
        """Load glitch HDF5 files — same GWOSC layout, label = 3."""
        gl_dir = os.path.join(self.data_root, "glitches")
        if not os.path.isdir(gl_dir):
            return 0
        n = 0
        for fname in sorted(os.listdir(gl_dir)):
            if not fname.endswith(".hdf5"):
                continue
            try:
                data   = load_gwosc_hdf5(os.path.join(gl_dir, fname))
                # For glitches: use centre of segment as pseudo-merger time
                t_mid  = data["t0"] + (len(data["strain"]) / (2 * data["fs"]))
                sp     = preprocess_detector(data, t_mid)          # (128, 128)
                sp_ch  = sp[:, :, np.newaxis]                      # (128, 128, 1)
                if self.dual_det:
                    sp_ch = np.concatenate([sp_ch, np.zeros_like(sp_ch)], axis=-1)
                specs.append(sp_ch); labels.append(3); n += 1
            except Exception as e:
                print(f"    [SKIP] {fname}: {e}")
        return n

    # ── Synthetic demo (no real data available) ─────────────────────

    def _synthetic_demo(self, n_per_class=500):
        """
        Synthetic spectrograms mimicking BBH/BNS/NSBH/Glitch morphology.
        Each class has a distinct chirp track in the time-frequency plane.
        """
        rng = np.random.default_rng(SEED)
        H = W = IMG_H
        C = self.channels
        specs, labels = [], []

        chirp_params = {
            0: dict(f0=20,  f1=100, alpha=3.0, amp=1.5, dur_frac=0.7),  # BBH: short fast
            1: dict(f0=10,  f1=30,  alpha=2.0, amp=1.2, dur_frac=1.0),  # BNS: long slow
            2: dict(f0=15,  f1=80,  alpha=2.5, amp=1.3, dur_frac=0.85), # NSBH: intermediate
        }

        for cls in range(NUM_CLASSES):
            for _ in range(n_per_class):
                base = rng.normal(0, 0.05, (H, W)).astype("float32")

                if cls in chirp_params:
                    p = chirp_params[cls]
                    t = np.linspace(0, 1, W)
                    f_track = p["f0"] + (p["f1"] - p["f0"]) * t**p["alpha"]
                    f_track_px = f_track * H / (p["f1"] * 1.2)  # map to pixel row
                    f_axis = np.arange(H, dtype=float)
                    t_end  = int(W * p["dur_frac"])
                    for ti in range(min(t_end, W)):
                        gauss = np.exp(-0.5 * ((f_axis - f_track_px[ti]) / 4)**2)
                        base[:, ti] += p["amp"] * gauss.astype("float32")
                else:  # Glitch: broadband blob
                    cx = rng.integers(15, W - 15)
                    cy = rng.integers(15, H - 15)
                    xx, yy = np.meshgrid(np.arange(W), np.arange(H))
                    blob   = np.exp(-((xx - cx)**2 + (yy - cy)**2) / 150)
                    base  += 2.0 * blob.astype("float32")

                # Normalise
                mn, mx = base.min(), base.max()
                base = (base - mn) / (mx - mn + 1e-8)

                # Build channel(s)
                sp = base[:, :, np.newaxis]               # (128,128,1)
                if self.dual_det:
                    # L1 = H1 + small noise (mimics real correlated signal)
                    l1 = base + rng.normal(0, 0.05, (H, W)).astype("float32")
                    l1 = np.clip(l1, 0, 1)
                    sp = np.stack([base, l1], axis=-1)    # (128,128,2)

                specs.append(sp); labels.append(cls)

        X = np.array(specs,  dtype="float32")
        y = np.array(labels, dtype="int32")
        print(f"  Synthetic demo: {len(y)} samples "
              f"({n_per_class} per class × {NUM_CLASSES} classes × {C} channel(s))")
        return X, y

    # ── Helpers ─────────────────────────────────────────────────────

    def _split(self, X, y):
        n = len(y)
        # If too few samples for a stratified split, fall back to copies
        # (occurs when only a handful of real HDF5 files are present;
        #  augment with synthetic data or download more events to fix this)
        if n < 10:
            print(f"\n[WARN] Only {n} sample(s) available — using full set for "
                  f"train/val/test (add more HDF5 files or run --demo for a "
                  f"proper training run).")
            return X, X, X, y, y, y

        try:
            X_tr, X_tmp, y_tr, y_tmp = train_test_split(
                X, y,
                test_size=self.val_frac + self.test_frac,
                stratify=y, random_state=SEED
            )
        except ValueError:
            # Stratify fails when a class has < 2 members
            X_tr, X_tmp, y_tr, y_tmp = train_test_split(
                X, y,
                test_size=self.val_frac + self.test_frac,
                stratify=None, random_state=SEED
            )

        rel_test = self.test_frac / (self.val_frac + self.test_frac)
        try:
            X_val, X_te, y_val, y_te = train_test_split(
                X_tmp, y_tmp,
                test_size=rel_test,
                stratify=y_tmp, random_state=SEED
            )
        except ValueError:
            X_val, X_te, y_val, y_te = train_test_split(
                X_tmp, y_tmp,
                test_size=rel_test,
                stratify=None, random_state=SEED
            )
        return X_tr, X_val, X_te, y_tr, y_val, y_te

    @staticmethod
    def _print_summary(y):
        print(f"\nDataset summary:")
        for i, n in enumerate(CLASS_NAMES):
            count = np.sum(y == i)
            print(f"  {n:8s}: {count:>5d}")
        print(f"  {'TOTAL':8s}: {len(y):>5d}")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # If real GW150914 files are in uploads, point data_root there
    uploads = "/mnt/user-data/uploads"
    h1_real = os.path.join(uploads, "GW150914_H1_32s.hdf5")
    data_root = uploads if os.path.exists(h1_real) else "data"

    print(f"Data root: {data_root}")
    ds = GWDataset(data_root=data_root, dual_det=True)
    X_tr, X_val, X_te, y_tr, y_val, y_te = ds.load()
    cw = GWDataset.class_weights(y_tr)

    print(f"\nX_train : {X_tr.shape}   dtype={X_tr.dtype}")
    print(f"X_val   : {X_val.shape}")
    print(f"X_test  : {X_te.shape}")
