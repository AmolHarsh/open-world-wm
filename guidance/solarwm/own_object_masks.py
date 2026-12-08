"""Stage 3 (CPU): where SolarWM drew its own version of the object in the unguided video.

TRACER (salient-object masks, guidance/common/masks.py) marks the salient object in every frame of the
unguided video: each frame is resized to 512 x 512 for TRACER, and the mask is resized back to the frame
size and thresholded at half.

Option --extend-up M (for an object whose top parts TRACER misses): in every frame after the first, the mask
becomes a box from the top of the frame down to the mask's lowest row, widened by M x the frame width on
both sides.

Input: the unguided SolarWM video. Output: an npz with mask (T, H, W) bool.

    python -m guidance.solarwm.own_object_masks --clip unguided.mp4 --out WORK/own_object_masks.npz [--extend-up 0.06]
    python -m guidance.solarwm.own_object_masks --masks WORK/own_object_masks.npz --extend-up 0.06 --out WORK/own_object_masks_up.npz
"""
import argparse

import numpy as np


def tracer_masks(clip):
    import imageio.v3 as iio
    from PIL import Image
    from guidance.common.masks import load_tracer, tracer_mask
    seg = load_tracer("cpu")
    return np.stack([tracer_mask(seg, Image.fromarray(frame)) for frame in iio.imread(clip)])


def extend_up(masks, margin):
    """Mask -> box from the top of the frame to its lowest row, widened by margin x width on both sides (frames 1 on)."""
    out = masks.copy()
    W = masks.shape[2]
    mg = int(margin * W)
    for t in range(1, len(masks)):
        if not masks[t].any():
            continue
        ys, xs = np.nonzero(masks[t])
        x0, x1, y1 = xs.min(), xs.max(), ys.max()
        out[t, :y1 + 1, max(0, x0 - mg):min(W, x1 + mg + 1)] = True
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--clip", help="the unguided SolarWM video")
    src.add_argument("--masks", help="an existing mask npz (to apply --extend-up only)")
    ap.add_argument("--extend-up", type=float, default=0.0, help="margin as a share of the frame width (0 = off)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = tracer_masks(a.clip) if a.clip else np.load(a.masks)["mask"]
    if a.extend_up > 0:
        m = extend_up(m, a.extend_up)
    np.savez_compressed(a.out, mask=m)
    print("frames", len(m), "coverage f0/20/40:", [round(float(m[t].mean()), 3) for t in (0, 20, 40)])


if __name__ == "__main__":
    main()
