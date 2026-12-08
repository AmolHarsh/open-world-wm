"""Uni3C step 3: the guide video, the 3D asset rendered along the camera trajectory into Uni3C's own scene.

The asset's Gaussians, at the placement they have in the first pass's point cloud, are rendered with gsplat on the 81
cameras of the first pass (cam_info.json: world-to-camera matrices and intrinsics, 768x480) and laid over the first-pass
clip, where Uni3C's own drawing of the object is erased: TRACER masks of the clip dilated 21 px plus the asset's outline
dilated 41 px (--column_up: also everything above the erased region up to the top of the frame, for thin parts the masks
miss), filled with LaMa. Frame 0 is the input image.
Inputs:  --cameras cam_info.json, --asset asset.ply, --placement ({"s", "R", "t"}: world = s R x + t), --first_pass_clip,
         --input_image, --tracer (npz "mask": one TRACER mask per frame of the first-pass clip), --lama
Output:  --out guide.npz with comp (81, 480, 768, 3) uint8 and obj (81, 480, 768) bool (asset alpha > 0.5)
Command line:
  python -m guidance.uni3c.render_guide --cameras first_pass/cam_info.json --asset asset.ply --placement placement.json \
      --first_pass_clip work/<video>/first_pass.mp4 --input_image input.png --tracer work/<video>/tracer.npz \
      --lama big-lama.pt --out work/<video>/guide.npz
Needs one GPU (gsplat, LaMa).
"""
import argparse
import json

import cv2
import numpy as np

from guidance.common.gaussians import read_ply, render
from guidance.common.lama import Lama
from guidance.common.video import read_video
from guidance.gen3c.splat import base_colour, centres, covariances, opacity


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cameras", required=True); ap.add_argument("--asset", required=True); ap.add_argument("--placement", required=True)
    ap.add_argument("--first_pass_clip", required=True); ap.add_argument("--input_image", required=True); ap.add_argument("--tracer", required=True)
    ap.add_argument("--lama", required=True); ap.add_argument("--column_up", action="store_true"); ap.add_argument("--column_margin", type=float, default=0.15)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device

    ci = json.load(open(a.cameras)); W, H = int(ci["width"]), int(ci["height"])
    K = np.array(ci["intrinsic"], float); w2c = np.array(ci["extrinsic"], float)
    pl = json.load(open(a.placement)); s, R, t = float(pl["s"]), np.array(pl["R"], float), np.array(pl["t"], float)
    g = read_ply(a.asset)
    mu = s * centres(g) @ R.T + t
    cov = (s ** 2) * np.einsum("ij,njk,lk->nil", R, covariances(g), R)
    RGB, ALP = render(mu, cov, opacity(g), base_colour(g), w2c, np.repeat(K[None], len(w2c), 0), W, H, device=dev)
    NF = len(RGB)

    res = np.stack([cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA) for fr in read_video(a.first_pass_clip)])
    assert len(res) == NF, (len(res), NF)
    ref = cv2.cvtColor(cv2.resize(cv2.imread(a.input_image), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    trm = np.load(a.tracer)["mask"]; assert trm.shape[0] == NF, trm.shape
    lama = Lama(a.lama, dev)

    comp, obj = [ref], [np.zeros((H, W), bool)]
    for k in range(1, NF):
        m = cv2.dilate((ALP[k] > 0.02).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        m |= cv2.dilate(cv2.resize(trm[k].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST), np.ones((21, 21), np.uint8)) > 0
        if a.column_up and m.any():   # thin parts above the object: erase up to the top of the frame
            xs_ = np.nonzero(m.any(0))[0]; mg = int(a.column_margin * W); x0_, x1_ = max(0, xs_.min() - mg), min(W, xs_.max() + 1 + mg)
            top_ = int(np.nonzero(m.any(1))[0].min()); m[:top_ + 1, x0_:x1_] = True; m[:, x0_:x1_] |= np.cumsum(m[::-1, x0_:x1_], 0)[::-1] > 0
        bg = lama.fill(res[k], m)
        a_ = ALP[k][..., None]
        comp.append((a_ * RGB[k] + (1 - a_) * bg).round().clip(0, 255).astype(np.uint8)); obj.append(ALP[k] > 0.5)
    np.savez_compressed(a.out, comp=np.stack(comp), obj=np.stack(obj))
    print(f"guide {a.out}: {NF} frames, object cover at frames 20/40/60 {[round(float((ALP[k] > 0.5).mean()), 4) for k in (20, 40, 60)]}")


if __name__ == "__main__":
    main()
