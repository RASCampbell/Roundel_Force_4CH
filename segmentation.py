"""segmentation.py — ML SAX segmentation (3D UNet ported from Roundel-Clinical).

The app calls ``segment_sax`` when a series is loaded WITHOUT a pre-segmented
mask, at the moment the user confirms the ED/ES frames. Everything after that
(cropping, smoothing, editing, metrics) works on the mask this returns, exactly
as it would on a supplied mask.

Entry point:  segment_sax(image, pixelspacing, thickness, frames)
Exit:         uint8 label map, same shape as image (0 bg, 1 myo, 2 blood pool)
"""

import functools
import os

import numpy as np
import torch

from UNet import UNet
from sliding_window_inference import monai_sliding_window_inference_3d
from model_utils import (resample_volume, crop_pad_image_only, z_normalise_image,
                         reverse_crop_pad, resample_mask, postprocess)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "initial_unet_model.pth")

# Model output classes: 0 bg, 1 LV, 2 RV, 3 LV_myo, 4 RV_myo.
# App classes:          0 bg, 1 myocardium, 2 blood pool (LV only; RV dropped).
_MODEL_TO_APP = np.array([0, 2, 0, 1, 0], dtype=np.uint8)


@functools.lru_cache(maxsize=1)
def _load_model():
    """Build the UNet and load its weights once per process."""
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Segmentation weights not found at {MODEL_PATH}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(
        in_channels=1, out_channels=5,
        filters=[32, 64, 128, 256, 320, 320, 320],
        kernel_sizes=[(1, 3, 3), (1, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3)],
        strides=[(1, 1, 1), (1, 2, 2), (1, 2, 2), (2, 2, 2), (1, 2, 2), (1, 2, 2), (1, 2, 2)],
        conv_blocks_per_level=2,
        rank=3,
        activation='leaky_relu',
        norm_type='InstanceNorm',
        final_activation='softmax',
        deep_supervision=True,
        num_ds_outputs=4,
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    return model.eval().to(device)


def _segment_frame(model, volume, pixelspacing):
    """Segment one 3D frame (rows, cols, slices). Returns 5-class labels, same shape."""
    resampled = resample_volume(volume.astype(np.float32), pixelspacing)
    cropped, meta = crop_pad_image_only(resampled)
    norm = z_normalise_image(cropped.copy())
    X = norm.transpose(2, 0, 1)[np.newaxis, np.newaxis, ...].astype(np.float32)
    prob_map, _ = monai_sliding_window_inference_3d(
        model, X,
        patch_size=(256, 256, 10),
        overlap=0.5,
        apply_softmax=False,
        out_channels=5,
        tta=False,
        deep_supervision=True,
    )
    pred = np.argmax(prob_map, axis=-1).astype(np.uint8)
    pred = reverse_crop_pad(pred, meta)
    return resample_mask(pred, pixelspacing)


def segment_sax(image, pixelspacing, thickness, frames, progress=None):
    """Segment the LV in a SAX cine stack.

    Args:
        image: float32 array (rows, cols, slices, frames), Roundel layout.
        pixelspacing: in-plane pixel size in mm.
        thickness: slice spacing in mm (unused; the model resamples in-plane only).
        frames: frame indices to segment, [ed_idx, es_idx]. Other frames stay 0.
        progress: optional callback ``progress(fraction, text)``, fraction in [0, 1].

    Returns:
        uint8 label map with the same shape as ``image``:
        0 = background, 1 = myocardium, 2 = blood pool.
    """
    report = progress or (lambda fraction, text: None)
    ts = sorted(set(int(t) for t in frames))
    role = {int(frames[0]): "ED"}
    if len(frames) > 1:
        role.setdefault(int(frames[1]), "ES")

    report(0.0, "Loading segmentation model...")
    model = _load_model()

    preds = []
    for i, t in enumerate(ts):
        report(0.1 + 0.8 * i / len(ts),
               f"Segmenting {role.get(t, 'frame')} (frame {t}) — {i + 1} of {len(ts)}")
        preds.append(_segment_frame(model, image[..., t], pixelspacing))
    pred = np.stack(preds, axis=-1)

    report(0.9, "Post-processing...")
    # resample_mask can be off by a pixel from the native size; crop/pad back
    pred = _fit_to(pred, image.shape[:2])
    pred = postprocess(pred)                     # still in 5-class scheme
    report(1.0, "Segmentation done")

    out = np.zeros(image.shape, dtype=np.uint8)
    out[..., ts] = _MODEL_TO_APP[pred]
    return out


def _fit_to(mask, hw):
    """Crop/zero-pad the first two axes of ``mask`` to ``hw``."""
    H, W = hw
    mask = mask[:H, :W]
    pad = [(0, H - mask.shape[0]), (0, W - mask.shape[1])] + [(0, 0)] * (mask.ndim - 2)
    return np.pad(mask, pad)


def validate_segmentation(labels, image_shape, frames):
    """Check a model output before the app uses it. Returns a uint8 label map."""
    labels = np.asarray(labels)
    if labels.shape != tuple(image_shape):
        raise ValueError(f"segment_sax returned shape {labels.shape}, expected {tuple(image_shape)}")
    labels = np.rint(labels).astype(np.uint8)
    if labels.max() > 2:
        raise ValueError(f"segment_sax returned label {labels.max()}; expected 0, 1 or 2")
    if not labels[..., frames].any():
        raise ValueError("segment_sax returned an empty mask for the selected ED/ES frames")
    return labels
