"""Stage 5. The guide video: the 3D asset rendered along the camera trajectory into the model's own scene.

Frame i of the 81 (orbit angle th = 360 i / 81):
  * frame 0 is the input image (cover-resized to 1360 x 768, area interpolation, centre crop);
  * the background comes from the model's own scene (stage 4) at that angle. The scene is two half-circles joined at
    180 degrees: th <= 90 -> frame round(th / 1.125) of the right quarter c1, th <= 180 -> frame round((th - 90) / 1.125)
    of c2; otherwise phi = 360 - th: phi <= 90 -> frame round(phi / 1.125) of the left quarter b1, else frame
    round((phi - 90) / 1.125) of b2. So frames 0-40 come from the right chain and 41-80 from the left chain, backwards;
  * the ground under an object on the ground is darkened by its shadow: x (1 - 0.55 a) with the contact shadow a, or
    x (1 - 0.18 blur_8(soft) - 0.20 blur_4(contact)) with the soft shadow; the factor is clipped to [0.3, 1];
  * the asset (stage 3 render, same cameras) is composited on top with its alpha.
Options (videos.json): shadow (contact, soft or none), guide_last_scene_frame (per quarter, the last frame that may be
used), guide_drop_specks (per frame, alpha pieces smaller than 2 % of the largest piece are removed).

Inputs: the input image, <work>/<object>/scene/{c1,c2,b1,b2}.mp4, asset_orbit.npz, shadow_orbit.npz
Output: <work>/<object>/guide.mp4 (81 frames, 16 fps)

Command (CPU):
  python -m guidance.realcam_i2v.guide --object ID_red_car --benchmark benchmark --work work/realcam_i2v
"""
import argparse
import os

import cv2
import imageio
import numpy as np

from . import common as C

SOFT = (0.18, 0.20, 8.0, 4.0)        # soft shadow: darkness of the soft and the tight part, their blur sigmas (px)
CONTACT_DARKNESS = 0.55


def read_frames(p):
    c = cv2.VideoCapture(p)
    fs = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        fs.append(cv2.resize(f, (C.W, C.H))[..., ::-1])
    return fs


def drop_specks(al):
    """Per frame, alpha pieces (alpha > 0.02) smaller than 2 % of the largest piece are set to 0."""
    for i in range(len(al)):
        n, lab, st, _ = cv2.connectedComponentsWithStats((al[i] > 0.02).astype(np.uint8))
        if n > 2:
            big = st[1:, cv2.CC_STAT_AREA].max()
            for k in range(1, n):
                if st[k, cv2.CC_STAT_AREA] < 0.02 * big:
                    al[i][lab == k] = 0
    return al


def input_frame(path):
    ph = cv2.imread(path)
    h0, w0 = ph.shape[:2]
    sc = max(C.H / h0, C.W / w0)
    ph = cv2.resize(ph, (int(round(w0 * sc)), int(round(h0 * sc))), interpolation=cv2.INTER_AREA)
    y0, x0 = (ph.shape[0] - C.H) // 2, (ph.shape[1] - C.W) // 2
    return ph[y0:y0 + C.H, x0:x0 + C.W, ::-1]


def scene_frame(Q, last, i):
    th = 360.0 * i / 81
    if th <= 90:
        return Q["c1"][min(last["c1"], round(th / 1.125))]
    if th <= 180:
        return Q["c2"][min(last["c2"], round((th - 90) / 1.125))]
    phi = 360 - th
    if phi <= 90:
        return Q["b1"][min(last["b1"], round(phi / 1.125))]
    return Q["b2"][min(last["b2"], round((phi - 90) / 1.125))]


def guide(obj, opt, benchmark, work):
    W_ = C.work_dir(work, obj)
    Q = {q: read_frames(os.path.join(W_, "scene", f"{q}.mp4")) for q in ("c1", "c2", "b1", "b2")}
    assert all(len(v) == C.FRAMES for v in Q.values()), {q: len(v) for q, v in Q.items()}
    last = {q: 80 for q in Q}
    last.update({k: int(v) for k, v in opt.get("guide_last_scene_frame", {}).items()})
    shadow = opt.get("shadow", "none")
    ob = np.load(os.path.join(W_, "asset_orbit.npz"))
    rgb, al = ob["rgb"], ob["alpha"].astype(np.float32) / 255
    if opt.get("guide_drop_specks"):
        al = drop_specks(al)
    if shadow != "none":
        sh = np.load(os.path.join(W_, "shadow_orbit.npz"))
        if shadow == "contact":
            con = sh["contact"].astype(np.float32) / 255
        else:
            soft, cont = sh["soft"].astype(np.float32) / 255, sh["contact"].astype(np.float32) / 255
    ph = input_frame(C.input_image(benchmark, obj))
    out = []
    for i in range(C.FRAMES):
        if i == 0:
            out.append(ph.copy())
            continue
        bg = scene_frame(Q, last, i)
        if shadow == "contact":
            dark = 1 - CONTACT_DARKNESS * con[i]
        elif shadow == "soft":
            dark = 1 - SOFT[0] * cv2.GaussianBlur(soft[i], (0, 0), SOFT[2]) - SOFT[1] * cv2.GaussianBlur(cont[i], (0, 0), SOFT[3])
        else:
            dark = np.ones(al[i].shape, np.float32)
        bgd = bg.astype(np.float32) * np.clip(dark, 0.3, 1)[..., None]
        m = al[i][..., None]
        out.append((rgb[i] * m + bgd * (1 - m)).round().clip(0, 255).astype(np.uint8))
    imageio.mimsave(os.path.join(W_, "guide.mp4"), out, fps=16, quality=9)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--object", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--videos", default=None)
    a = ap.parse_args()
    v = C.load_videos(a.videos)
    guide(a.object, C.object_options(v, a.object), a.benchmark, a.work)


if __name__ == "__main__":
    main()
