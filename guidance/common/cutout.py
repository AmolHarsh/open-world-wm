"""Cut the object out of the input image, as the picture given to Gemini 3 Pro Image.

TRACER finds the object in the input image. Pieces smaller than 20% of the largest piece are dropped and holes
are filled. The object (mask grown by 2 pixels) is shown on plain grey, cropped to its box enlarged 1.4 times and
widened to 16:9, and resized to 960 pixels wide. The viewpoint stays that of the input image; only the scene is gone.

Inputs:  the input image.
Outputs: OUT_DIR/object_mask.npz (key "input": the object mask at the input image's size) and OUT_DIR/cutout.png.

    python -m guidance.common.cutout --image INPUT.png --out-dir OUT_DIR
"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

from guidance.common.masks import keep_large_pieces, load_tracer, tracer_mask

GREY = 200          # background of the cut-out
GROW = 2            # mask dilation in pixels
MARGIN = 1.4        # crop = object box x 1.4, widened to 16:9
WIDTH = 960         # width of the cut-out


def object_mask(seg, image):
    return keep_large_pieces(tracer_mask(seg, image))


def make_cutout(image, mask):
    """The object on grey, cropped around it at 16:9 and resized to 960 px wide (PIL image)."""
    im = np.asarray(image.convert("RGB"))
    m = binary_dilation(mask.astype(bool), iterations=GROW)
    out = np.full_like(im, GREY)
    out[m] = im[m]
    H, W = m.shape
    ys, xs = np.nonzero(m)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    bw, bh = (xs.max() - xs.min()) * MARGIN, (ys.max() - ys.min()) * MARGIN
    if bw / bh < 16 / 9:
        bw = bh * 16 / 9
    else:
        bh = bw * 9 / 16
    x0, y0 = int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2))
    x1, y1 = int(min(W, x0 + bw)), int(min(H, y0 + bh))
    crop = Image.fromarray(out[y0:y1, x0:x1])
    return crop.resize((WIDTH, int(crop.height * WIDTH / crop.width)), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--image", required=True, help="the input image")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cpu", help="device for TRACER")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    image = Image.open(a.image).convert("RGB")
    mask = object_mask(load_tracer(a.device), image)
    assert mask.any(), "TRACER found no object in the input image"
    np.savez_compressed(os.path.join(a.out_dir, "object_mask.npz"), input=mask)
    make_cutout(image, mask).save(os.path.join(a.out_dir, "cutout.png"))


if __name__ == "__main__":
    main()
