# Gravitational Wave Signal Classifier
### Deep Learning Pipeline · BTech Final Year Research Project

---

## What's New — Updated for Real GWOSC Data

This version is **fully grounded** in the real HDF5 file structure confirmed
from `GW150914_H1_32s.hdf5` and `GW150914_L1_32s.hdf5`:

| HDF5 path | Shape | Details |
|---|---|---|
| `strain/Strain` | `(131072,)` float64 | 32 s × 4096 Hz |
| `strain/Strain.attrs["Xstart"]` | scalar int64 | GPS start = 1126259446 |
| `strain/Strain.attrs["Xspacing"]` | scalar float64 | 0.000244140625 = 1/4096 |
| `meta/Detector` | scalar string | "H1" or "L1" |
| `quality/simple/DQmask` | `(32,)` uint32 | 127 = all 7 DQ flags set ✓ |
| `quality/injections/Injmask` | `(32,)` uint32 | hardware injection flags |

**Verified outputs on real GW150914 data:**
- H1 peak whitened strain ≈ 7.7 σ (published SNR ~8.5 per detector)
- L1 peak whitened strain ≈ 6.8 σ
- Dual-channel spectrogram: `(128, 128, 2)` float32, values in `[0, 1]`

---

## Model: GW-ResNet-Attention (Dual-Detector)

```
Input (128, 128, 2)  — H1 channel + L1 channel
    │
    ├─ Dual-Stream Stem
    │   ├─ H1: Conv 5×5 → BN → ReLU  (32 filters)
    │   ├─ L1: Conv 5×5 → BN → ReLU  (32 filters)
    │   └─ Concatenate → Conv 1×1 (64 filters) → MaxPool 3×3 s=2
    │
    ├─ Stage 1: PreAct-ResBlock×2  — 64 filters
    ├─ Stage 2: PreAct-ResBlock×2  — 128 filters  (stride-2)
    ├─ Stage 3: PreAct-ResBlock×2  — 256 filters  (stride-2)
    ├─ Stage 4: PreAct-ResBlock×2  — 512 filters  (stride-2)
    │
    ├─ Spatial Attention Gate (highlights chirp sweep)
    ├─ GlobalAvgPool + GlobalMaxPool → Concat (1024,)
    ├─ Dense 512 → BN → ReLU → Dropout(0.4)
    ├─ Dense 128 → BN → ReLU → Dropout(0.2)
    └─ Softmax → 4 classes (BBH, BNS, NSBH, Glitch)
```

---

## Preprocessing Pipeline

```
raw h(t) from strain/Strain
    ↓  Tukey edge taper (α=0.1) — suppress ringing
    ↓  Butterworth bandpass 30–350 Hz, order=8, zero-phase
    ↓  Welch ASD whitening (4-s segments, 50% overlap)
       + freq-domain zero-out below 20 Hz / above 400 Hz
       + unit-std normalisation → H1 peak ≈ 7.7 for GW150914
    ↓  Crop [t_merge − 0.5 s, t_merge + 0.25 s]
       → 3072 samples (0.75 s) at 4096 Hz
    ↓  STFT (nperseg=256=62.5ms, noverlap=240, 93.75% overlap)
    ↓  Log1p compression, frequency crop 30–350 Hz
    ↓  Bilinear resize → 128×128
    ↓  Min-max normalise [0,1]
    → (128, 128, 2) float32  — H1 + L1 stacked
```

---

## Quick Start

```bash
pip install -r requirements.txt

# With your GWOSC HDF5 files in data/
python train.py --data_root data/ --epochs 100

# Auto-detect files in uploads directory
python train.py --auto_uploads --epochs 100

# Synthetic demo (no files needed)
python train.py --demo --epochs 10

# Single-detector mode (H1 only, 1-channel)
python train.py --data_root data/ --single_det
```

---

## Adding More Events

Download additional 32-second strain files from [gwosc.org](https://gwosc.org):
- Use the Data Finder for any event in the GWTC catalogue
- Download H1 and L1 HDF5 files for each event
- Name them `{event}_{detector}_32s.hdf5`
- Place in your `--data_root` directory

The catalogue in `dataset.py → GWOSC_CATALOGUE` covers O1/O2/O3 events
(GW150914, GW151226, GW170814, GW170817, GW190425, GW190814, GW200105, GW200115).
Add new events by appending entries to that dict.

---

## Output Files

| File | Description |
|---|---|
| `gw_classifier_final.keras` | Trained Keras model |
| `training_history.png` | Accuracy & loss curves |
| `confusion_matrix.png` | Per-class confusion matrix |
| `roc_curves.png` | One-vs-Rest ROC + AUC |
| `gradcam_grid.png` | Grad-CAM attention overlays |

---

## References

- Abbott et al. (LIGO), *GW150914*, PRL 116 (2016)
- George & Huerta, *Deep Learning for Real-time GW Detection*, PLB 778 (2018)
- LIGO/Virgo GWOSC: https://gwosc.org
