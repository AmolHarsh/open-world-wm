"""Prepare the input image and the two synthesized views for TRELLIS: one object-only crop and mask per picture.

1. TRACER masks the object in each of the three pictures.
2. The synthesized views have a plain background, so their masks are refined by modelling that background
   (guidance.common.masks.matte_plain_background); the input image keeps its TRACER mask.
3. Each picture keeps the main group of its mask, everything else is painted flat grey (118, 118, 118), and a
   16:9 window is cropped in which the object spans 62% of the width (or of the height, if that is the tighter
   side), resized to 896 x 504.

Inputs:  the input image and the synthesized views at 90 and 180 degrees.
Outputs: OUT_DIR/{input,090,180}_obj.png, OUT_DIR/{input,090,180}_objmask.png, OUT_DIR/masks.npz (full-size masks:
         input, 090, 180, and the TRACER masks of the views as 090_tracer, 180_tracer) and OUT_DIR/crop_boxes.json
         (each crop window in the picture's own pixels).

    python -m guidance.common.prepare_views --image INPUT.png --view90 OUT_DIR/view_090.png --view180 OUT_DIR/view_180.png --out-dir OUT_DIR
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

from guidance.common.masks import load_tracer, main_group, matte_plain_background, tracer_mask

OUT_W, OUT_H = 896, 504
GREY = (118, 118, 118)
FILL = 0.62              # the object spans this fraction of the crop
VIEWS = ("input", "090", "180")
PLAIN = ("090", "180")   # pictures on a plain background


def crop_object(image, mask):
    """Object-only crop (PIL RGB), its mask crop (PIL L) and the crop window."""
    W, H = image.size
    m = mask
    if m.shape != (H, W):
        m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
    m = main_group(m)
    a = np.array(image.convert("RGB"))
    a[~m] = GREY
    pad = max(W, H)
    canvas = Image.new("RGB", (W + 2 * pad, H + 2 * pad), GREY)
    canvas.paste(Image.fromarray(a), (pad, pad))
    mc = np.zeros((H + 2 * pad, W + 2 * pad), np.uint8)
    mc[pad:pad + H, pad:pad + W] = m * 255
    ys, xs = np.nonzero(m)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    bw, bh = xs.max() - xs.min(), ys.max() - ys.min()
    cw = max(bw / FILL, bh / FILL * OUT_W / OUT_H)
    ch = cw * OUT_H / OUT_W
    x0, y0 = cx - cw / 2, cy - ch / 2
    box = (int(round(x0 + pad)), int(round(y0 + pad)), int(round(x0 + cw + pad)), int(round(y0 + ch + pad)))
    obj = canvas.crop(box).resize((OUT_W, OUT_H), Image.LANCZOS)
    objmask = Image.fromarray(mc).crop(box).resize((OUT_W, OUT_H), Image.NEAREST)
    window = {"x0": float(x0), "y0": float(y0), "cw": float(cw), "ch": float(ch), "W": W, "H": H, "object_frac": float(m.mean())}
    return obj, objmask, window


def touches_edge(m):
    b = max(2, int(0.004 * max(m.shape)))
    return [s for s, part in (("left", m[:, :b]), ("right", m[:, -b:]), ("top", m[:b]), ("bottom", m[-b:])) if part.any()]


def prepare(pictures, out_dir, seg):
    """pictures: {"input": PIL, "090": PIL, "180": PIL}."""
    masks = {v: tracer_mask(seg, pictures[v]) for v in VIEWS}
    for v in PLAIN:
        masks[f"{v}_tracer"] = masks[v]
        masks[v] = matte_plain_background(pictures[v], masks[f"{v}_tracer"])
    np.savez_compressed(os.path.join(out_dir, "masks.npz"), **masks)
    windows = {}
    for v in VIEWS:
        assert masks[v].any(), f"no object found in the {v} picture"
        edge = touches_edge(masks[v])
        if edge:
            print(f"warning: the object in the {v} picture touches the {', '.join(edge)} edge and may be cut off")
        obj, objmask, windows[v] = crop_object(pictures[v], masks[v])
        obj.save(os.path.join(out_dir, f"{v}_obj.png"))
        objmask.save(os.path.join(out_dir, f"{v}_objmask.png"))
    with open(os.path.join(out_dir, "crop_boxes.json"), "w") as f:
        json.dump(windows, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--image", required=True, help="the input image")
    ap.add_argument("--view90", required=True, help="the synthesized view at 90 degrees")
    ap.add_argument("--view180", required=True, help="the synthesized view at 180 degrees")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cpu", help="device for TRACER")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pictures = {"input": Image.open(a.image).convert("RGB"), "090": Image.open(a.view90).convert("RGB"),
                "180": Image.open(a.view180).convert("RGB")}
    prepare(pictures, a.out_dir, load_tracer(a.device))


if __name__ == "__main__":
    main()
