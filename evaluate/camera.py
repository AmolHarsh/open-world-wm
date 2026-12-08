"""Measure how far the camera of a generated video turns, with the Pi3X pose estimator.

Pi3X recovers a camera pose for each sampled frame. The yaw of every frame relative to the first frame,
unwrapped, gives the turn curve that frames.py uses to choose the graded views.

Requires the Pi3 code (https://github.com/yyfz/Pi3) importable as `pi3`, and a CUDA GPU.

    python -m evaluate.camera --clip video.mp4 --out probe.json [--stride 1 | --points 81] [--crop last_1280]
"""
import argparse
import json

import imageio.v3 as iio
import numpy as np
from PIL import Image

from .frames import crop_generated

PIXELS = 255000          # about 255k pixels per frame given to Pi3X, sides multiples of 14


def sample_indices(n_frames, stride=1, points=None):
    """Frames given to the estimator: every `stride`-th frame (plus the last), or `points` evenly spaced frames."""
    if points:
        return sorted(set(np.linspace(0, n_frames - 1, points).round().astype(int).tolist()))
    idx = list(range(0, n_frames, stride)) + ([n_frames - 1] if (n_frames - 1) % stride else [])
    return sorted(set(idx))


def yaw_curve_from_poses(c2w):
    """Yaw of each camera relative to the first one, in degrees, unwrapped and signed so that the curve ends positive."""
    R = c2w[:, :3, :3]
    r0 = R[0].T
    yaw = np.array([np.degrees(np.arctan2((r0 @ r)[0, 2], (r0 @ r)[2, 2])) for r in R])
    yaw = np.unwrap(np.radians(yaw))
    yaw = np.degrees(yaw - yaw[0])
    return yaw if abs(yaw[-1]) < 1e-9 or yaw[-1] > 0 else -yaw


def load_estimator():
    from pi3.models.pi3x import Pi3X
    return Pi3X.from_pretrained("yyfz233/Pi3X").cuda().eval()


def probe(clip, stride=1, points=None, crop=None, model=None):
    """Turn curve of one video. crop: None, or "last_1280" for videos that write the generated view after other panels."""
    import torch
    vid = np.asarray(iio.imread(clip))
    idx = sample_indices(len(vid), stride, points)
    view = [crop_generated(vid[i], crop) for i in idx]
    h, w = view[0].shape[:2]
    s = (PIXELS / (h * w)) ** 0.5
    H, W = int(round(h * s / 14) * 14), int(round(w * s / 14) * 14)
    fr = np.stack([np.asarray(Image.fromarray(v).resize((W, H), Image.LANCZOS)) for v in view])
    imgs = torch.from_numpy(fr).permute(0, 3, 1, 2).float().div_(255.).cuda()
    model = model or load_estimator()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        res = model(imgs[None])
    c2w = res["camera_poses"][0].float().cpu().numpy()
    del imgs, res
    yaw = yaw_curve_from_poses(c2w)
    return {"clip": clip, "n_frames": len(vid), "crop": crop, "sampled_frames": idx, "yaw_curve": [round(float(x), 2) for x in yaw],
            "final_turn_deg": float(abs(yaw[-1])), "camera_poses": c2w.tolist()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--points", type=int, default=None)
    ap.add_argument("--crop", default=None, choices=[None, "last_1280", "right_half"])
    a = ap.parse_args()
    out = probe(a.clip, a.stride, a.points, a.crop)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{a.clip}: {len(out['yaw_curve'])} probe points, final turn {out['final_turn_deg']:.1f} deg")
