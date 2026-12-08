"""Choose and cut the graded views of a generated orbit video.

For each target angle (45, 90, 135 and 180 degrees) the graded frame is the first frame at which the camera
has turned at least that far from the input view, measured by the camera probe (camera.py). A target the
camera never reaches is not cut; it scores 0.

If the probe fails, as in space and sky scenes, the frame is taken where the commanded trajectory reaches
the angle (see `commanded_frames`). Explicit frame indices can also be given (`cut_views(..., frames=...)`).

Frames are saved as PNG with the long side capped at 960 pixels (Lanczos).
"""
import json
import os

import imageio.v3 as iio
import numpy as np
from PIL import Image

TARGETS = (45, 90, 135, 180)
MAX_SIDE = 960


def turn_from_start(yaw_curve):
    """Absolute turn from the first probe point, in degrees, after unwrapping."""
    u = np.degrees(np.unwrap(np.radians(np.asarray(yaw_curve, dtype=float))))
    return np.abs(u - u[0])


def pick(yaw_curve, targets=TARGETS):
    """Probe-curve index of the first point at or past each target, with the turn reached there; None if never reached."""
    y = turn_from_start(yaw_curve)
    out = {}
    for t in targets:
        hit = np.where(y >= t)[0]
        out[t] = (int(hit[0]), float(y[hit[0]])) if len(hit) else None
    return out


def curve_to_frame(curve_index, n_frames, n_curve):
    """Map a probe-curve index to a video frame index (the probe may sample fewer frames than the video has)."""
    return int(round(curve_index * (n_frames - 1) / float(n_curve - 1)))


def measured_frames(yaw_curve, n_frames, targets=TARGETS):
    """{target: (frame index, measured turn)} for the targets the camera reaches."""
    n_curve = len(yaw_curve)
    return {t: (curve_to_frame(s[0], n_frames, n_curve), s[1]) for t, s in pick(yaw_curve, targets).items() if s is not None}


def commanded_frames(n_frames, targets=TARGETS):
    """{target: frame index} where a 360-degree commanded orbit over the whole video reaches each target."""
    return {t: int(round(t / 360.0 * (n_frames - 1))) for t in targets}


def cap(im, max_side=MAX_SIDE):
    if max(im.size) <= max_side:
        return im
    k = max_side / float(max(im.size))
    return im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)


def crop_generated(frame, crop):
    """Keep only the generated view of models that write extra panels next to it."""
    if crop is None:
        return frame
    if crop == "right_half":
        return frame[:, frame.shape[1] // 2:]
    if crop == "last_1280":                      # GEN3C: the generated view is the last 1280 columns
        return frame[:, -1280:]
    raise ValueError(crop)


def cut_views(clip, out_dir, yaw_curve=None, frames=None, crop=None, targets=TARGETS, measured=None, sources=None):
    """Write az045.png ... az180.png and samples.json into out_dir.

    frames: optional {target: frame index}; if not given, frames come from yaw_curve (the measured rule).
    measured, sources: optional {target: measured turn} and {target: how the frame was chosen}, recorded in samples.json.
    """
    vid = np.asarray(iio.imread(clip))
    n_frames = len(vid)
    if frames is None:
        sel = measured_frames(yaw_curve, n_frames, targets)
        frames = {t: f for t, (f, _) in sel.items()}
        turned = {t: a for t, (_, a) in sel.items()}
    else:
        turned = dict(measured or {})
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for t in targets:
        if t not in frames or frames[t] is None:
            continue
        fr = crop_generated(vid[frames[t]], crop)
        name = "az%03d.png" % t
        cap(Image.fromarray(fr).convert("RGB")).save(os.path.join(out_dir, name))
        row = {"target_deg": t, "file": name, "frame_index": int(frames[t])}
        if turned.get(t) is not None:
            row["measured_deg"] = round(turned[t], 2)
        if sources and t in sources:
            row["chosen_by"] = sources[t]
        rows.append(row)
    info = {"clip": os.path.basename(clip), "n_frames": n_frames, "targets": list(targets), "views": rows,
            "not_reached": [t for t in targets if t not in frames or frames[t] is None]}
    with open(os.path.join(out_dir, "samples.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info
