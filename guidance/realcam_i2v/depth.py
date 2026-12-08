"""Stage 2. RealCam-I2V's own metric depth of the input image with the object erased.

The depth is computed exactly as RealCam-I2V's scene preview computes it: the image is resized and centre-cropped to
1360 x 768 with RealCam-I2V's own function, and Metric3D (ViT-L, the checkpoint RealCam-I2V uses) runs with RealCam-I2V's
intrinsics (fx = fy = half the larger resized side, principal point at the centre of the resized image). The preview
code throws the depth away; this stage keeps it, because the placement (stage 3) fits the ground plane to it.

Input:  <work>/<object>/input_erased.png (stage 1)
Output: <work>/<object>/depth.npz with depth [768, 1360] in metres, intr [fx, fy, cx, cy] and frame (the 768 x 1360 RGB crop)

Command (one GPU):
  python -m guidance.realcam_i2v.depth --object ID_red_car --work work/realcam_i2v --realcam RealCam-I2V/finetune
"""
import argparse
import os
import sys

import numpy as np

from . import common as C
from .realcam_run import DEPTH_MODEL, enter_realcam, no_display


def depth(obj, work, realcam):
    W_ = os.path.abspath(C.work_dir(work, obj))
    enter_realcam(realcam)
    sys.path.append(os.path.join(os.getcwd(), "Metric3D"))
    no_display()
    import torch
    from einops import rearrange
    from PIL import Image
    from image_to_video import _resize_for_rectangle_crop
    import demo.preview as pv

    img = np.array(Image.open(os.path.join(W_, "input_erased.png")).convert("RGB"))
    frames = rearrange(torch.from_numpy(img), "h w c -> c 1 h w")
    frames, rH, rW = _resize_for_rectangle_crop(frames, C.H, C.W)
    frames = rearrange(frames, "c 1 h w -> 1 h w c").numpy()
    fx = fy = 0.5 * max(rH, rW)
    intr = [fx, fy, 0.5 * rW, 0.5 * rH]
    d = pv.Previewer(DEPTH_MODEL).estimate_depths(frames, intr)[0]
    np.savez_compressed(os.path.join(W_, "depth.npz"), depth=d.astype(np.float32), intr=np.array(intr), frame=frames[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--object", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--realcam", required=True, help="the RealCam-I2V repository's finetune folder")
    a = ap.parse_args()
    depth(a.object, a.work, a.realcam)


if __name__ == "__main__":
    main()
