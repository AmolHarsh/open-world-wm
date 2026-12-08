"""GEN3C step 3: the guide video, the 3D asset rendered along the camera trajectory into GEN3C's own scene.

The asset's Gaussians, at their final placement in the cache, are rendered with gsplat on the 121 cameras of the cache
(1280x704) and laid over a background video drawn by GEN3C itself:
  --background own_scene    GEN3C's own scene without the object (the scene pass on cache_scene.npz); nothing is erased
  --background first_pass   a GEN3C clip of the same trajectory with the asset in its 3D cache (the first pass), where GEN3C's
                            drawing of the object is erased: TRACER masks of that clip dilated 21 px, the asset's outline
                            dilated 41 px and, with --first_pass_cache, the object as it was in that cache (its slot-1 points
                            on its cameras, closed 9 px) dilated 41 px; the erased pixels are filled with LaMa
Frame 0 is the input image (the cache's first key frame). Only the generated view of a GEN3C clip (its last 1280 columns) is used.
Inputs:  --cache (cameras and input image), --asset, --placement ({"A", "b"}), --background_clip, and for first_pass
         --tracer (npz "mask": one TRACER mask per frame of the first-pass clip) and --lama
Output:  --out guide.npz with comp (121, 704, 1280, 3) uint8 and obj (121, 704, 1280) bool (asset alpha > 0.5)
Command line:
  python -m guidance.gen3c.render_guide --cache work/<video>/cache_guided.npz --asset asset.ply \
      --placement work/<video>/placement_guided.json --background own_scene --background_clip work/<video>/scene.mp4 \
      --out work/<video>/guide.npz
Needs one GPU (gsplat, LaMa).
"""
import argparse
import json

import cv2
import numpy as np

from guidance.common.gaussians import read_ply, render
from guidance.common.lama import Lama
from guidance.common.video import read_video
from guidance.gen3c.splat import gaussians_in_world


def generated_view(path, W, H, NF):
    """The generated view of a GEN3C clip: its last W columns (the clip shows the rendered cache next to it)."""
    out = [fr[:, -W:] for fr in read_video(path)]
    assert all(fr.shape[0] == H for fr in out), "unexpected clip height"
    out = np.stack(out)
    assert len(out) == NF, (len(out), NF)
    return out


def cache_object_mask(zo, k, W, H, P1):
    """Pixels covered by the cache's slot-1 points on camera k (the object as GEN3C held it in that cache)."""
    w2o = zo["w2cs_all"].astype(np.float64); Ko = zo["Ks_all"].astype(np.float64)
    Pc = P1 @ w2o[k][:3, :3].T + w2o[k][:3, 3]; uvw = Pc @ Ko[k].T; ok = uvw[:, 2] > 1e-4
    u = uvw[ok, 0] / uvw[ok, 2]; v = uvw[ok, 1] / uvw[ok, 2]
    kk = (u >= 0) & (u < W) & (v >= 0) & (v < H); m = np.zeros((H, W), np.uint8); m[v[kk].astype(int), u[kk].astype(int)] = 1
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True); ap.add_argument("--asset", required=True); ap.add_argument("--placement", required=True)
    ap.add_argument("--background", required=True, choices=["own_scene", "first_pass"]); ap.add_argument("--background_clip", required=True)
    ap.add_argument("--tracer"); ap.add_argument("--first_pass_cache"); ap.add_argument("--lama")
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device

    z = np.load(a.cache); w2c = z["w2cs_all"].astype(np.float64); Ks = z["Ks_all"].astype(np.float64); NF = len(w2c)
    H, W = z["images_key_frames"].shape[-2:]
    ref = np.clip((z["images_key_frames"][0].transpose(1, 2, 0) + 1) * 127.5, 0, 255).round().astype(np.uint8)
    pj = json.load(open(a.placement)); A, b = np.array(pj["A"], float), np.array(pj["b"], float)
    mu, cov, opa, col = gaussians_in_world(read_ply(a.asset), A, b)
    RGB, ALP = render(mu, cov, opa, col, w2c, Ks, W, H, device=dev)

    if a.background == "own_scene":
        bgv = generated_view(a.background_clip, W, H, NF)
    else:
        assert a.tracer and a.lama, "the first-pass background needs --tracer and --lama"
        res = generated_view(a.background_clip, W, H, NF)
        trm = np.load(a.tracer)["mask"]; assert trm.shape[0] == NF, trm.shape
        P1 = None
        if a.first_pass_cache:
            zo = np.load(a.first_pass_cache)
            P1 = zo["points_key_frames"][1].reshape(-1, 3)[zo["mask_key_frames"][1, 0].reshape(-1) > 0.5].astype(np.float64)
            P1 = P1[np.random.default_rng(0).choice(len(P1), min(len(P1), 200000), replace=False)]
        lama = Lama(a.lama, dev)
        bgv = [res[0]]
        for k in range(1, NF):
            m = cv2.dilate((ALP[k] > 0.02).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
            if P1 is not None:
                m |= cv2.dilate(cache_object_mask(zo, k, W, H, P1), np.ones((41, 41), np.uint8)) > 0
            m |= cv2.dilate(cv2.resize(trm[k].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST), np.ones((21, 21), np.uint8)) > 0
            bgv.append(lama.fill(res[k], m))
        bgv = np.stack(bgv)

    comp, obj = [ref], [np.zeros((H, W), bool)]
    for k in range(1, NF):
        a_ = ALP[k][..., None]
        comp.append((a_ * RGB[k] + (1 - a_) * bgv[k]).round().clip(0, 255).astype(np.uint8)); obj.append(ALP[k] > 0.5)
    np.savez_compressed(a.out, comp=np.stack(comp), obj=np.stack(obj))
    print(f"guide {a.out}: {NF} frames, object cover at frames 30/60/90 "
          f"{[round(float((ALP[k] > 0.5).mean()), 4) for k in (30, 60, 90)]}")


if __name__ == "__main__":
    main()
