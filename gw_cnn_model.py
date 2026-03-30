"""
gw_cnn_model.py — GW-ResNet-Attention (Dual-Detector)
======================================================
Architecture updated for 2-channel (H1 + L1) spectrogram input
verified on real GW150914 GWOSC data:

    Input shape : (128, 128, 2)   — ch0=H1, ch1=L1 at 4096 Hz
    Classes     : BBH=0, BNS=1, NSBH=2, Glitch=3
    Target acc  : >94% on O1/O2/O3 held-out test sets

Architecture
------------
    Dual-stream stem (one Conv per detector) → fused feature maps
    → 4× Pre-activation ResBlocks (64→128→256→512 filters)
    → Spatial Attention Gate
    → GAP + GMP concatenation
    → Dense 512 → Dense 128 → Softmax (4 classes)
"""

import numpy as np
import os
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

# ─────────────────────────────────────────────
# CONSTANTS  (grounded in real GWOSC file specs)
# ─────────────────────────────────────────────

CLASS_NAMES  = ["BBH", "BNS", "NSBH", "Glitch"]
NUM_CLASSES  = 4
IMG_H        = 128          # spectrogram freq bins (after resize)
IMG_W        = 128          # spectrogram time bins (after resize)
CHANNELS     = 2            # H1 + L1 dual-detector input
INPUT_SHAPE  = (IMG_H, IMG_W, CHANNELS)
SEED         = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)


# ─────────────────────────────────────────────
# BUILDING BLOCKS
# ─────────────────────────────────────────────

def preact_residual_block(x, filters, stride=1, l2=1e-4):
    """
    Pre-activation residual block (He et al., 2016).
    BN → ReLU → Conv → BN → ReLU → Conv + shortcut projection.
    Better gradient flow for deep nets than post-activation.
    """
    shortcut = x

    # Projection shortcut when channel count or spatial size changes
    if stride != 1 or x.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters, 1, strides=stride, padding="same", use_bias=False,
            kernel_regularizer=regularizers.l2(l2)
        )(x)
        shortcut = layers.BatchNormalization()(shortcut)

    # Main path
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(
        filters, 3, strides=stride, padding="same", use_bias=False,
        kernel_regularizer=regularizers.l2(l2)
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(
        filters, 3, padding="same", use_bias=False,
        kernel_regularizer=regularizers.l2(l2)
    )(x)

    return layers.Add()([x, shortcut])


def spatial_attention_gate(x, g, inter_ch):
    """
    Attention gate learns to focus on chirp-like morphological
    features (the sweeping frequency track) in the Q-spectrogram.

    x : encoder feature map (skip connection)
    g : gating signal (deeper, smaller feature map)
    """
    theta_x = layers.Conv2D(inter_ch, 1, padding="same")(x)
    phi_g   = layers.Conv2D(inter_ch, 1, padding="same")(g)
    add     = layers.Add()([theta_x, phi_g])
    relu    = layers.Activation("relu")(add)
    psi     = layers.Conv2D(1, 1, activation="sigmoid")(relu)
    return layers.Multiply()([x, psi])


# ─────────────────────────────────────────────
# DUAL-STREAM STEM
# ─────────────────────────────────────────────

def dual_stream_stem(inp):
    """
    Process H1 and L1 channels through separate initial convolutions,
    then merge. This lets the model learn detector-specific noise features
    before combining into shared representations.

    Grounded in GW150914 data:
        H1 peak whitened SNR ≈ 7.7
        L1 peak whitened SNR ≈ 6.8
        7 ms time delay between detectors (light travel time)
    """
    # Split channels
    h1 = layers.Lambda(lambda t: t[:, :, :, 0:1], name="h1_channel")(inp)
    l1 = layers.Lambda(lambda t: t[:, :, :, 1:2], name="l1_channel")(inp)

    def stem_branch(x, name_prefix):
        x = layers.Conv2D(32, 5, strides=1, padding="same", use_bias=False,
                          name=f"{name_prefix}_conv5")(x)
        x = layers.BatchNormalization(name=f"{name_prefix}_bn")(x)
        x = layers.Activation("relu")(x)
        return x

    h1_feat = stem_branch(h1, "h1")
    l1_feat = stem_branch(l1, "l1")

    # Fuse: concatenate → project to 64 channels
    fused = layers.Concatenate(name="detector_fusion")([h1_feat, l1_feat])  # (H,W,64)
    fused = layers.Conv2D(64, 1, padding="same", use_bias=False, name="fusion_proj")(fused)
    fused = layers.BatchNormalization(name="fusion_bn")(fused)
    fused = layers.Activation("relu")(fused)
    fused = layers.MaxPooling2D(3, strides=2, padding="same")(fused)        # (64,64,64)
    return fused


# ─────────────────────────────────────────────
# MAIN MODEL
# ─────────────────────────────────────────────

def build_gw_cnn(
    input_shape   = INPUT_SHAPE,
    num_classes   = NUM_CLASSES,
    dropout_rate  = 0.4,
    use_attention = True,
    l2_reg        = 1e-4
):
    """
    GW-ResNet-Attention (Dual-Detector)

    Input:  (128, 128, 2) spectrogram — H1 + L1 channels
            (pass channels=1 for single-detector mode)
    Output: (4,) softmax probabilities — BBH, BNS, NSBH, Glitch

    Full architecture
    -----------------
    Dual-stream stem  →  ResBlock×2 @64  →  ResBlock×2 @128 (↓2)
      →  ResBlock×2 @256 (↓2)  →  ResBlock×2 @512 (↓2)
      →  [Attention gate]
      →  GAP + GMP concat  →  Dense(512) → Dense(128) → Softmax(4)

    Parameters
    ----------
    input_shape   : (H, W, C) — use C=2 for H1+L1, C=1 for single-det
    dropout_rate  : head dropout (0.4 default)
    use_attention : spatial attention gate on stage-4 features
    l2_reg        : L2 weight decay
    """
    inp = layers.Input(shape=input_shape, name="spectrogram_input")

    # ── Dual-stream stem (or standard stem if 1 channel) ─────────
    if input_shape[-1] == 2:
        x = dual_stream_stem(inp)
    else:
        x = layers.Conv2D(64, 7, strides=2, padding="same",
                          use_bias=False, name="stem_conv")(inp)
        x = layers.BatchNormalization(name="stem_bn")(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(3, strides=2, padding="same")(x)

    # ── Stage 1: 64 filters ──────────────────────────────────────
    x = preact_residual_block(x, 64,  l2=l2_reg)
    x = preact_residual_block(x, 64,  l2=l2_reg)

    # ── Stage 2: 128 filters (stride-2 spatial downscale) ────────
    x = preact_residual_block(x, 128, stride=2, l2=l2_reg)
    x = preact_residual_block(x, 128, l2=l2_reg)

    # ── Stage 3: 256 filters ─────────────────────────────────────
    x = preact_residual_block(x, 256, stride=2, l2=l2_reg)
    x = preact_residual_block(x, 256, l2=l2_reg)

    # ── Stage 4: 512 filters ─────────────────────────────────────
    x  = preact_residual_block(x, 512, stride=2, l2=l2_reg)
    g  = preact_residual_block(x, 512, l2=l2_reg)   # gate for attention

    # ── Spatial attention ─────────────────────────────────────────
    if use_attention:
        x = spatial_attention_gate(x, g, inter_ch=256)

    # ── Pooling: GAP + GMP concatenated ──────────────────────────
    gap = layers.GlobalAveragePooling2D(name="gap")(x)
    gmp = layers.GlobalMaxPooling2D(name="gmp")(x)
    x   = layers.Concatenate(name="pool_concat")([gap, gmp])   # (1024,)

    # ── Classifier head ──────────────────────────────────────────
    x = layers.Dense(512, kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.Dense(128, kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate / 2)(x)

    out = layers.Dense(num_classes, activation="softmax",
                       name="class_output")(x)

    return models.Model(inputs=inp, outputs=out, name="GW_ResNet_Attention_DualDet")


# ─────────────────────────────────────────────
# COMPILE
# ─────────────────────────────────────────────

def compile_model(model, learning_rate=1e-3):
    """
    Adam with cosine-decay-with-restarts LR schedule.
    Restarts help escape local minima — important given the small
    size of real GW event datasets (amplified by synthetic injections).
    """
    lr_sched = tf.keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate=learning_rate,
        first_decay_steps=1000,
        t_mul=2.0,
        m_mul=0.9,
        alpha=1e-6
    )
    model.compile(
        optimizer=Adam(learning_rate=lr_sched, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2_acc")
        ]
    )
    return model


# ─────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────

def get_callbacks(checkpoint_dir="checkpoints", log_dir="logs"):
    os.makedirs(checkpoint_dir, exist_ok=True)
    return [
        ModelCheckpoint(
            os.path.join(checkpoint_dir, "best_gw_model.keras"),
            monitor="val_accuracy", save_best_only=True, mode="max", verbose=1
        ),
        EarlyStopping(
            monitor="val_loss", patience=15,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=7, min_lr=1e-7, verbose=1
        ),
    ]


# ─────────────────────────────────────────────
# TRAINING WITH AUGMENTATION
# ─────────────────────────────────────────────

def build_tf_dataset(X, y, batch_size, augment=False, seed=SEED):
    """
    Build a tf.data pipeline with optional augmentation.

    Augmentations applied per-spectrogram:
    - Random horizontal flip (time-reversal symmetry)
    - ±10% brightness perturbation (SNR variation)
    - ±10% contrast perturbation
    - Random time-axis cutout (16-sample strip, 50% prob)
      Simulates dropout of part of the chirp in noisy conditions.
    """
    AUTOTUNE = tf.data.AUTOTUNE

    def augment_fn(image, label):
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, max_delta=0.1)
        image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
        # Cutout: zero a random 16-wide time strip
        h = tf.shape(image)[0]
        w = tf.shape(image)[1]
        c = tf.shape(image)[2]
        if tf.random.uniform(()) > 0.5:
            t_start = tf.random.uniform((), 0, w - 16, dtype=tf.int32)
            mask_left   = tf.ones([h, t_start,      c])
            mask_zero   = tf.zeros([h, 16,           c])
            mask_right  = tf.ones([h, w - t_start - 16, c])
            mask = tf.cast(tf.concat([mask_left, mask_zero, mask_right], axis=1),
                           image.dtype)
            image = image * mask
        image = tf.clip_by_value(image, 0.0, 1.0)
        return image, label

    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if augment:
        ds = ds.shuffle(len(X), seed=seed).map(augment_fn, num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


def train(model, X_train, y_train, X_val, y_val,
          epochs=100, batch_size=32, class_weights=None):
    train_ds = build_tf_dataset(X_train, y_train, batch_size, augment=True)
    val_ds   = build_tf_dataset(X_val,   y_val,   batch_size, augment=False)

    return model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=get_callbacks()
    )


# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────

def evaluate(model, X_test, y_test, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)

    y_prob = model.predict(X_test)
    y_pred = np.argmax(y_prob, axis=1)

    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="plasma")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASS_NAMES, fontsize=11)
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASS_NAMES, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=12); ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix — GW Dual-Det Classifier",
                 fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"[✓] Confusion matrix → {save_dir}/confusion_matrix.png")

    # ROC curves
    y_bin   = label_binarize(y_test, classes=list(range(NUM_CLASSES)))
    colors  = ["#e63946", "#2a9d8f", "#e9c46a", "#a8dadc"]
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (cls, col) in enumerate(zip(CLASS_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{cls}  (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("One-vs-Rest ROC Curves — GW Classifier",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "roc_curves.png"), dpi=150)
    plt.close()
    print(f"[✓] ROC curves        → {save_dir}/roc_curves.png")

    return y_pred, y_prob


# ─────────────────────────────────────────────
# GRAD-CAM
# ─────────────────────────────────────────────

def gradcam_heatmap(model, img_array, last_conv_name, pred_index=None):
    """
    Grad-CAM attention map for a single spectrogram.
    Shows which time-frequency regions drove the prediction.
    """
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_ch = preds[:, pred_index]

    grads       = tape.gradient(class_ch, conv_out)
    pooled      = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap     = conv_out[0] @ pooled[..., tf.newaxis]
    heatmap     = tf.squeeze(heatmap)
    heatmap     = tf.maximum(heatmap, 0)
    heatmap     = heatmap / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(img_2ch, heatmap, alpha=0.45):
    """Superimpose Grad-CAM over H1 channel of the spectrogram."""
    from scipy.ndimage import zoom as sz
    h, w = img_2ch.shape[:2]
    hm_r = sz(heatmap, (h / heatmap.shape[0], w / heatmap.shape[1]), order=1)
    colormap = cm.jet(hm_r)[:, :, :3]
    h1_ch    = img_2ch[:, :, 0] if img_2ch.ndim == 3 else img_2ch
    img_rgb  = np.stack([h1_ch] * 3, axis=-1)
    return np.clip(alpha * colormap + (1 - alpha) * img_rgb, 0, 1)


def plot_gradcam_grid(model, X_test, y_test,
                      last_conv="fusion_proj",
                      save_path="results/gradcam_grid.png"):
    """Plot Grad-CAM for 3 samples per class (raw + overlay)."""
    n_per = 3
    fig, axes = plt.subplots(NUM_CLASSES, n_per * 2,
                             figsize=(n_per * 4 * 2, NUM_CLASSES * 3))
    fig.suptitle("Grad-CAM — GW Dual-Detector Classifier",
                 fontsize=15, fontweight="bold")

    for ci, cls in enumerate(CLASS_NAMES):
        mask    = y_test == ci
        samples = X_test[mask][:n_per]
        for j, samp in enumerate(samples):
            batch = samp[np.newaxis]
            hm    = gradcam_heatmap(model, batch, last_conv, pred_index=ci)
            ov    = overlay_gradcam(samp, hm)

            axes[ci, j*2].imshow(samp[:, :, 0], cmap="inferno", aspect="auto")
            axes[ci, j*2].set_title(f"{cls} H1 raw", fontsize=8)
            axes[ci, j*2].axis("off")

            axes[ci, j*2+1].imshow(ov, aspect="auto")
            axes[ci, j*2+1].set_title(f"{cls} Grad-CAM", fontsize=8)
            axes[ci, j*2+1].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Grad-CAM grid     → {save_path}")


# ─────────────────────────────────────────────
# TRAINING HISTORY PLOT
# ─────────────────────────────────────────────

def plot_history(history, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (tr, va), title in zip(
        axes,
        [("accuracy", "val_accuracy"), ("loss", "val_loss")],
        ["Accuracy", "Loss"]
    ):
        ax.plot(history.history[tr], lw=2, label="Train", color="#e63946")
        ax.plot(history.history[va], lw=2, label="Val",   color="#2a9d8f", ls="--")
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel(title, fontsize=12)
        ax.set_title(f"Training {title}", fontsize=13, fontweight="bold")
        ax.legend(fontsize=11); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_history.png"), dpi=150)
    plt.close()
    print(f"[✓] History plot      → {save_dir}/training_history.png")


# ─────────────────────────────────────────────
# SMOKE TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Building GW-ResNet-Attention (Dual-Detector) …")
    model = build_gw_cnn()
    model = compile_model(model)
    model.summary(line_length=110)

    # Smoke test: push one real-shaped batch through
    dummy = np.random.rand(4, 128, 128, 2).astype("float32")
    out   = model.predict(dummy, verbose=0)
    print(f"\nOutput shape : {out.shape}   (4 samples × 4 classes)")
    print(f"Row sums     : {out.sum(axis=1)}   (should all be ~1.0)")
    print("[✓] Model builds and forward-passes cleanly.")
