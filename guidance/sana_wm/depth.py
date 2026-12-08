"""SANA-WM step 0 (optional): metric depth of SANA-WM's crop of the input image.

Metric3D (ViT-large, metric_depth_vit_large_800k.pth) through RealCam-I2V's own preview code (demo/preview.py,
`Previewer.estimate_depths`), given SANA-WM's 1280 x 704 crop and its lens (fx, fy, cx, cy). The released depth maps
(depth.npy) are the output of this step; the steps after it read the file.

Inputs:  --image (input image), --intrinsics, --realcam_finetune (RealCam-I2V's finetune/ folder: demo/preview.py,
         Metric3D/ and pretrained/Metric3D/metric_depth_vit_large_800k.pth)
Outputs: --out depth.npy (704 x 1280 float32, metres)
Command line:
  python -m guidance.sana_wm.depth --image IN.png --intrinsics intrinsics.npy --realcam_finetune RealCam-I2V/finetune \
      --out work/<video>/depth.npy
Needs one GPU.
"""
import argparse
import os
import sys
import types

import numpy as np

from guidance.sana_wm.common import sana_crop, sana_lens


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--image", required=True)
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--realcam_finetune", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    crop, size = sana_crop(a.image)
    lens = list(sana_lens(a.intrinsics, size))
    root = os.path.abspath(a.realcam_finetune)
    sys.path.insert(0, root)
    sys.path.insert(0, os.path.dirname(root))
    sys.path.append(os.path.join(root, "Metric3D"))
    # demo/preview.py imports pyvirtualdisplay for its point renderer, which is not used here
    fake = types.ModuleType("pyvirtualdisplay")

    class _NoDisplay:
        def __init__(self, *args, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False
    fake.Display = _NoDisplay
    sys.modules["pyvirtualdisplay"] = fake
    cwd = os.getcwd()
    os.chdir(root)
    try:
        import demo.preview as pv
        prev = pv.Previewer("pretrained/Metric3D/metric_depth_vit_large_800k.pth")
        d = prev.estimate_depths(crop[None], lens)[0].astype(np.float32)
    finally:
        os.chdir(cwd)
    np.save(a.out, d)
    print(f"depth {d.shape}, median {np.median(d):.2f} m")


if __name__ == "__main__":
    main()
