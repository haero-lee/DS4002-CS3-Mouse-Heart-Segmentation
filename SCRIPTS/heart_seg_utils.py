"""
===============================================================================
heart_seg_utils.py
===============================================================================
PURPOSE
    Helper functions for the case study "Tracing a Mouse Heart with Deep
    Learning". The starter notebook (heart_seg_starter.ipynb) imports this file
    so that the notebook can focus on the ideas instead of the plumbing.

    What is in here:
        1. Loading the data      load_mouse, list_mice, labeled_frames
        2. Picking ED and ES      find_ed_es
        3. Building a dataset     split_mice, make_slices, normalise
        4. The model              build_unet
        5. Loss and metrics       dice_coef, dice_loss_plus_ce, dice_myo, dice_blood
        6. Augmentation           augment_batch, batch_generator
        7. Evaluation             predict_frame, score_mouse
        8. Pictures               show_overlay

DATA
    Mouse cine short-axis MRI from Shah et al. (2026), downloaded from
    https://github.com/mrphys/Open-Source_Pre-Clinical_Segmentation (Data/ folder).
    Each file MouseN.h5 holds:
        Images           (256, 256, slices, frames)   MRI intensities
        Masks            same shape                  0 background, 1 myocardium, 2 blood pool
        Frames_with_ROI  list of frames the expert traced

REQUIREMENTS
    numpy, h5py, matplotlib, tensorflow (2.x)

NOTES
    - All frame and slice indices inside the code start at 0. Printouts add 1.
    - This code was written for teaching. It is simple on purpose.

AUTHOR
    Haero Lee, DS 4002 (University of Virginia), December 2026. MIT License.
===============================================================================
"""

import glob
import os
import re

import h5py
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

NUM_CLASSES = 3                      # 0 background, 1 myocardium, 2 blood pool
MYO, BLOOD = 1, 2
CLASS_NAMES = {MYO: "myocardium", BLOOD: "blood pool"}


# =============================================================================
# 1. Loading the data
# =============================================================================
def list_mice(data_dir):
    """Return mouse IDs ('Mouse1', 'Mouse2', ...) found in data_dir, sorted by number."""
    files = glob.glob(os.path.join(data_dir, "Mouse*.h5"))
    ids = [os.path.splitext(os.path.basename(f))[0] for f in files]
    return sorted(ids, key=lambda m: int(re.sub(r"\D", "", m)))


def load_mouse(data_dir, mouse_id):
    """
    Read one mouse file.
    Returns images (H, W, S, F), masks (H, W, S, F) and the list of traced frames.
    """
    with h5py.File(os.path.join(data_dir, f"{mouse_id}.h5"), "r") as f:
        images = f["Images"][:].astype(np.float32)
        masks = f["Masks"][:].astype(np.uint8)
        frames = sorted(int(x) for x in np.ravel(f["Frames_with_ROI"][:]))
    return images, masks, frames


def labeled_frames(masks, frames):
    """Keep only listed frames that really contain at least one traced pixel."""
    return [f for f in frames if masks[..., f].any()]


def n_labeled_slices(masks, frame):
    """How many slices of one frame have any expert tracing."""
    return int(sum(masks[:, :, s, frame].any() for s in range(masks.shape[2])))


# =============================================================================
# 2. Picking end-diastole (ED) and end-systole (ES)
# =============================================================================
def find_ed_es(masks, frames):
    """
    ED (heart relaxed)  = the first traced frame.
    ES (heart squeezed) = the traced frame with the SMALLEST blood pool,
                          but only among frames traced on (almost) as many
                          slices as ED. A frame traced on only 2 slices would
                          otherwise look 'small' just because it is mostly
                          untraced.
    Returns (ed, es); es is -1 if the mouse has only one traced frame.
    """
    frames = labeled_frames(masks, frames)
    ed = frames[0]
    n_ed = n_labeled_slices(masks, ed)
    candidates = [f for f in frames[1:] if n_labeled_slices(masks, f) >= n_ed - 1]
    if not candidates:                      # fall back to any other traced frame
        candidates = frames[1:]
    if not candidates:
        return ed, -1
    es = min(candidates, key=lambda f: int((masks[..., f] == BLOOD).sum()))
    return ed, es


# =============================================================================
# 3. Building a dataset
# =============================================================================
def split_mice(mouse_ids, n_train, n_val, n_test, seed=42):
    """
    Randomly assign WHOLE MICE to train / validation / test.
    Splitting by mouse (not by image) stops slices from the same heart
    appearing in two sets, which would make test scores look too good.
    """
    assert n_train + n_val + n_test <= len(mouse_ids), "Not enough mice for that split"
    rng = np.random.default_rng(seed)
    shuffled = [str(m) for m in rng.permutation(mouse_ids)]
    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    test = shuffled[n_train + n_val:n_train + n_val + n_test]
    return train, val, test


def normalise(img2d):
    """Scale one 2D image to [0, 1] (darkest pixel -> 0, brightest -> 1)."""
    lo, hi = img2d.min(), img2d.max()
    return (img2d - lo) / (hi - lo) if hi > lo else np.zeros_like(img2d)


def make_slices(data_dir, mouse_ids):
    """
    Turn every traced frame of every mouse into 2D training examples.
    Returns X (N, 256, 256, 1) in [0, 1] and Y (N, 256, 256) with labels 0/1/2.
    """
    xs, ys = [], []
    for m in mouse_ids:
        images, masks, frames = load_mouse(data_dir, m)
        for f in labeled_frames(masks, frames):
            for s in range(images.shape[2]):
                xs.append(normalise(images[:, :, s, f]))
                ys.append(masks[:, :, s, f])
    return np.stack(xs)[..., None].astype(np.float32), np.stack(ys).astype(np.uint8)


# =============================================================================
# 4. The model: a standard 2D U-Net
# =============================================================================
def _conv_block(x, filters):
    """Two rounds of (3x3 convolution -> batch norm -> ReLU)."""
    for _ in range(2):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
    return x


def build_unet(input_shape=(256, 256, 1), base_filters=32, depth=4):
    """
    Encoder: conv block, then halve the image size (depth times).
    Bottleneck: the smallest, deepest level.
    Decoder: double the size, join the matching encoder output (skip
    connection), conv block. Output: a probability for each of the 3 classes
    at every pixel.
    """
    inputs = tf.keras.Input(shape=input_shape)
    x, skips = inputs, []
    for d in range(depth):
        x = _conv_block(x, base_filters * 2 ** d)
        skips.append(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
    x = _conv_block(x, base_filters * 2 ** depth)
    for d in reversed(range(depth)):
        x = tf.keras.layers.Conv2DTranspose(base_filters * 2 ** d, 2, strides=2, padding="same")(x)
        x = tf.keras.layers.Concatenate()([x, skips[d]])
        x = _conv_block(x, base_filters * 2 ** d)
    outputs = tf.keras.layers.Conv2D(NUM_CLASSES, 1, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="unet2d")


# =============================================================================
# 5. Loss and metrics
# =============================================================================
def dice_coef(y_true, y_pred, smooth=1e-6):
    """Dice = 2 * overlap / (size of A + size of B). 1 = perfect, 0 = no overlap."""
    y_true, y_pred = tf.cast(y_true, tf.float32), tf.cast(y_pred, tf.float32)
    inter = tf.reduce_sum(y_true * y_pred)
    return (2.0 * inter + smooth) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth)


def dice_myo(y_true, y_pred):
    """Soft Dice for the myocardium channel (shown during training)."""
    return dice_coef(y_true[..., MYO], y_pred[..., MYO])


def dice_blood(y_true, y_pred):
    """Soft Dice for the blood pool channel (shown during training)."""
    return dice_coef(y_true[..., BLOOD], y_pred[..., BLOOD])


def dice_loss_plus_ce(y_true, y_pred):
    """
    Loss = (1 - mean Dice of the two heart classes) + cross-entropy.
    Most pixels are background, so Dice keeps the model focused on the heart.
    """
    y_true, y_pred = tf.cast(y_true, tf.float32), tf.cast(y_pred, tf.float32)
    dice = 0.5 * (dice_myo(y_true, y_pred) + dice_blood(y_true, y_pred))
    ce = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(y_true, y_pred))
    return (1.0 - dice) + ce


# =============================================================================
# 6. Augmentation (training data only)
# =============================================================================
def augment_batch(x, y, rng):
    """Random flips, 90-degree turns and small brightness changes, applied to image AND mask."""
    x, y = x.copy(), y.copy()
    for i in range(len(x)):
        if rng.random() < 0.5:
            x[i], y[i] = x[i][:, ::-1], y[i][:, ::-1]
        if rng.random() < 0.5:
            x[i], y[i] = x[i][::-1], y[i][::-1]
        k = rng.integers(4)
        x[i], y[i] = np.rot90(x[i], k), np.rot90(y[i], k)
        x[i] = np.clip(x[i] * rng.uniform(0.9, 1.1), 0, 1)
    return x, y


def batch_generator(X, Y, batch_size=16, augment=True, seed=0):
    """Endless stream of (images, one-hot masks) batches for model.fit()."""
    rng = np.random.default_rng(seed)
    while True:
        idx = rng.integers(0, len(X), batch_size)
        xb, yb = X[idx], Y[idx]
        if augment:
            xb, yb = augment_batch(xb, yb, rng)
        yield xb, tf.keras.utils.to_categorical(yb, NUM_CLASSES).astype(np.float32)


# =============================================================================
# 7. Evaluation
# =============================================================================
def predict_frame(model, images, frame):
    """Segment every slice of one frame. Returns labels (H, W, S) with values 0/1/2."""
    stack = np.stack([normalise(images[:, :, s, frame]) for s in range(images.shape[2])])
    probs = model.predict(stack[..., None], verbose=0)
    return np.moveaxis(np.argmax(probs, axis=-1).astype(np.uint8), 0, -1)


def hard_dice(gt, pred):
    """Dice for two yes/no masks; returns 1.0 if both are empty."""
    total = gt.sum() + pred.sum()
    return 1.0 if total == 0 else float(2.0 * np.logical_and(gt, pred).sum() / total)


def score_mouse(model, data_dir, mouse_id):
    """
    Whole-stack Dice for one test mouse, separately for each structure at ED
    and at ES (all slices of that frame pooled together).
    Returns a dict like {'mouse': 'Mouse6', 'ED_myocardium': 0.89, ...}.
    """
    images, masks, frames = load_mouse(data_dir, mouse_id)
    ed, es = find_ed_es(masks, frames)
    row = {"mouse": mouse_id, "ED_frame": ed + 1, "ES_frame": es + 1}
    for phase, f in [("ED", ed), ("ES", es)]:
        if f < 0:
            continue
        pred, gt = predict_frame(model, images, f), masks[..., f]
        for c, name in CLASS_NAMES.items():
            row[f"{phase}_{name.replace(' ', '_')}"] = hard_dice(gt == c, pred == c)
    return row


# =============================================================================
# 8. Pictures
# =============================================================================
def _colour(mask):
    """Myocardium = orange, blood pool = green, background = transparent."""
    rgba = np.zeros((*mask.shape, 4))
    rgba[mask == MYO] = (0.93, 0.63, 0.0, 0.6)
    rgba[mask == BLOOD] = (0.11, 0.69, 0.48, 0.6)
    return rgba


def show_overlay(image2d, gt2d, pred2d=None, title=""):
    """Plot the MRI slice, the expert mask and (optionally) the model's mask side by side."""
    panels = [("MRI", None), ("Expert", gt2d)] + ([("Model", pred2d)] if pred2d is not None else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    for ax, (name, m) in zip(axes, panels):
        ax.imshow(normalise(image2d), cmap="gray")
        if m is not None:
            ax.imshow(_colour(m))
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    return fig
