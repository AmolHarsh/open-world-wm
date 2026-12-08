"""Stage 4: the guide video over SolarWM's own scene without the original object.

SolarWM's own drawing of the object in its unguided video (the TRACER masks of own_object_masks.py, dilated by
a 31 x 31 box) is filled by LaMa in every frame after the first, and the render of the 3D asset
(render_asset.py) is laid over the filled frames by its alpha. Frame 0 stays the unguided video's first frame,
which is the input image.

The guide file holds the frames (`comp`), the object mask (`obj`: render alpha > 0.5, off in frame 0) and the
scene mask (`clear`: every other pixel, off in frame 0). run_guided.py pins `obj` and `clear` at different steps.

Inputs: the unguided video, render.npz, the own-object masks, big-lama.pt.
Output: guide.npz with comp (81, 480, 864, 3) uint8, obj and clear (81, 480, 864) bool.

    python -m guidance.solarwm.scene_guide --unguided unguided.mp4 --render WORK/render.npz \
        --masks WORK/own_object_masks.npz --lama big-lama.pt --out WORK/guide.npz [--device cuda]
"""
import argparse

import numpy as np

from guidance.common.lama import Lama
from guidance.common.video import read_video

DILATE = 31      # box size that widens SolarWM's own-object mask before the fill


def scene_guide(unguided, render, masks, lama):
    import cv2
    rgb = render["rgb"].astype(np.float32)
    alpha = render["alpha"].astype(np.float32)
    plain = np.stack(read_video(unguided))
    n = min(len(rgb), len(plain))
    al = alpha[:n, ..., None]
    obj = alpha[:n] > 0.5
    obj[0] = False
    H, W = plain.shape[1:3]
    assert masks.shape[0] >= n and masks.shape[1:] == (H, W), masks.shape
    comp = []
    for t in range(n):
        m = cv2.dilate(masks[t].astype(np.uint8), np.ones((DILATE, DILATE), np.uint8)) > 0
        if t == 0:
            m[:] = False
        bg = lama.fill(plain[t], m) if m.any() else plain[t]
        comp.append((al[t] * rgb[t] + (1 - al[t]) * bg).round().clip(0, 255).astype(np.uint8))
    clear = ~obj
    clear[0] = False
    return np.stack(comp), obj, clear


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unguided", required=True, help="the unguided SolarWM video")
    ap.add_argument("--render", required=True, help="render.npz from render_asset.py")
    ap.add_argument("--masks", required=True, help="own-object masks from own_object_masks.py")
    ap.add_argument("--lama", required=True, help="big-lama.pt (TorchScript)")
    ap.add_argument("--out", required=True, help="guide.npz")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    comp, obj, clear = scene_guide(a.unguided, np.load(a.render), np.load(a.masks)["mask"], Lama(a.lama, a.device))
    np.savez_compressed(a.out, comp=comp, obj=obj, clear=clear)
    print(f"guide {len(comp)} frames; object cover f10/20/30/40 {[round(float(obj[t].mean()), 3) for t in (10, 20, 30, 40)]}")


if __name__ == "__main__":
    main()
