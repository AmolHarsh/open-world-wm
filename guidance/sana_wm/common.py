"""Shared pieces of the SANA-WM guidance: SANA-WM's crop of the input image and its lens, the camera paths, the 3D asset
reader, the ground-plane fit and file locations.

SANA-WM makes 481 frames of 1280 x 704 (the input frame and 480 generated frames). Its own code resizes the input image
with Lanczos so that it covers 1280 x 704, crops the centre, and maps the intrinsics file through the same resize and
crop. Every stage here uses that crop and lens (computed in float64 from the float32 intrinsics file).

File locations (relative to the folders given on the command line):
  <benchmark>/inputs_960x540/<object>.png the 960 x 540 copy of the input image, as the model received it
  <benchmark>/captions/<object>.txt       the caption
  <assets>/<file named in videos.json>    the 3D asset and the per-object inputs of this guidance
  <work>/<video>/                         everything this guidance writes for one video
"""
import json
import os

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 1280, 704            # SANA-WM's video size
NUM_FRAMES = 481                     # the input frame + 480 generated frames (30 s at 16 fps)
LATENT_T, LATENT_H, LATENT_W = 61, 22, 40   # SANA-WM latent grid: 8 frames and 32 x 32 pixels per cell
CAMERA_UP = np.array([0.0, -1.0, 0.0])   # up in OpenCV camera axes

HERE = os.path.dirname(os.path.abspath(__file__))


def load_videos(path=None):
    """videos.json: the common inputs, the per-object inputs and the list of guided videos."""
    with open(path or os.path.join(HERE, "videos.json")) as f:
        return json.load(f)


def find_video(videos, name):
    for v in videos["videos"]:
        if v["video"] == name:
            return v
    raise KeyError(f"{name} is not in videos.json")


def input_image(benchmark, obj):
    return os.path.join(benchmark, "inputs_960x540", f"{obj}.png")


def caption_file(benchmark, obj):
    return os.path.join(benchmark, "captions", f"{obj}.txt")


def work_dir(work, video):
    d = os.path.join(work, video)
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------------------------------------------------------------
# SANA-WM's crop and lens
# ---------------------------------------------------------------------------------------------------------------------

def crop_geometry(image_size):
    """(rw, rh, left, top) of SANA-WM's resize-then-centre-crop for an input image of (width, height)."""
    sw, sh = image_size
    sc = max(HEIGHT / sh, WIDTH / sw)
    rw, rh = max(WIDTH, int(round(sw * sc))), max(HEIGHT, int(round(sh * sc)))
    return rw, rh, (rw - WIDTH) // 2, (rh - HEIGHT) // 2


def sana_crop(image_path):
    """SANA-WM's 1280 x 704 crop of an image (uint8 RGB) and the input image size (width, height)."""
    im = Image.open(image_path).convert("RGB")
    sw, sh = im.size
    rw, rh, left, top = crop_geometry((sw, sh))
    crop = np.asarray(im.resize((rw, rh), Image.LANCZOS).crop((left, top, left + WIDTH, top + HEIGHT)))
    return crop, (sw, sh)


def sana_lens(intrinsics_path, image_size):
    """fx, fy, cx, cy of SANA-WM's crop: the 3x3 intrinsics file mapped through the resize and the crop."""
    sw, sh = image_size
    rw, rh, left, top = crop_geometry(image_size)
    K3 = np.load(intrinsics_path).astype(np.float32).astype(np.float64)
    return K3[0, 0] * rw / sw, K3[1, 1] * rh / sh, K3[0, 2] * rw / sw - left, K3[1, 2] * rh / sh - top


def pixel_rays(fx, fy, cx, cy):
    """Per-pixel ray directions (z = 1) at the pixel centres of the 1280 x 704 crop, and the pixel rows (v)."""
    vv, uu = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64) + 0.5
    return np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], -1), vv


# ---------------------------------------------------------------------------------------------------------------------
# Camera paths (481 OpenCV camera-to-world matrices)
# ---------------------------------------------------------------------------------------------------------------------

def load_benchmark_path(path):
    """SANA-WM's benchmark orbit, read as SANA-WM reads a camera file (float32), in float64."""
    c2w = np.load(path).astype(np.float32).astype(np.float64)
    assert c2w.shape == (NUM_FRAMES, 4, 4), c2w.shape
    return c2w


def load_camera_path(path, benchmark_c2w):
    """A guidance camera path (camera_path.py); it must start at the benchmark's first camera."""
    c2w = np.load(path).astype(np.float64)
    assert c2w.shape == (NUM_FRAMES, 4, 4) and np.abs(c2w[0] - benchmark_c2w[0]).max() < 1e-5, \
        "the camera path must start at the benchmark camera 0"
    return c2w


def orbit_depth(benchmark_c2w):
    """Depth, in camera 0, of the mean of the 481 camera centres (the scale the depth map is matched to)."""
    w2c = np.linalg.inv(benchmark_c2w)
    ctr_w = benchmark_c2w[:, :3, 3].mean(0)
    return float((w2c[0, :3, :3] @ ctr_w + w2c[0, :3, 3])[2])


# ---------------------------------------------------------------------------------------------------------------------
# The ground plane of the input image
# ---------------------------------------------------------------------------------------------------------------------

def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def ground_plane(points, sel):
    """Dominant plane of the 3D points `points[sel]` (camera-0 axes): RANSAC with 3000 tries on at most 30000 points
    (seed 0), inlier = within 1 % of the median point distance; the plane is refitted to its inliers by SVD and its
    normal points towards the camera. Returns (point on the plane, unit normal, inlier share, inlier threshold);
    with fewer than 1000 points there is no plane (share 0)."""
    Pf = points[sel]
    rng = np.random.default_rng(0)
    best = None
    thr = 0.0
    if len(Pf) >= 1000:
        Pf = Pf[rng.choice(len(Pf), min(30000, len(Pf)), replace=False)]
        thr = 0.01 * np.median(np.linalg.norm(Pf, axis=1))
        for _ in range(3000):
            a, b, c = Pf[rng.choice(len(Pf), 3, replace=False)]
            n = np.cross(b - a, c - a)
            ln = np.linalg.norm(n)
            if ln < 1e-12:
                continue
            n /= ln
            inl = np.abs((Pf - a) @ n) < thr
            if best is None or inl.sum() > best[0]:
                best = (inl.sum(), inl)
    if best is None:
        return np.zeros(3), CAMERA_UP.copy(), 0.0, 0.0
    Q = Pf[best[1]]
    cf = Q.mean(0)
    ng = np.linalg.svd(Q - cf, full_matrices=False)[2][2]       # only V is needed (the thin SVD gives the same V)
    ng = ng if ng @ (-cf) > 0 else -ng
    return cf, ng, float(best[1].mean()), thr


def ground_found(fit, normal):
    """The ground rule: at least half of the points lie on the plane and its normal is within 60 deg of the camera's up."""
    return fit >= 0.5 and angle_deg(normal, CAMERA_UP) <= 60


# ---------------------------------------------------------------------------------------------------------------------
# The placement of the 3D asset (reading the asset: guidance/common/gaussians.py)
# ---------------------------------------------------------------------------------------------------------------------

def load_placement(path):
    """placement.json: {"A": 3x3, "b": 3}, the map x -> A x + b of the asset into SANA-WM's camera 0 (OpenCV axes)."""
    with open(path) as f:
        p = json.load(f)
    return np.array(p["A"], dtype=np.float64), np.array(p["b"], dtype=np.float64)
