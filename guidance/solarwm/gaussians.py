"""The 3D asset as 3D Gaussians: reading, placement into a camera, and rendering with gsplat.

The 3D asset is a Gaussian PLY in the layout TRELLIS writes (x y z, f_dc_0..2, opacity, scale_0..2, rot_0..3).
Its placement file holds the affine map that puts the asset where the input image shows the object
(`A`, `b`), the object centre (`centre_cam`) and the object's up direction (`up_cam`) in the input camera,
and that camera's intrinsics `Ku` (768 x 480 pixels).

Only `render` needs a GPU (gsplat). Everything else runs on a CPU. Reading the PLY, the rotations and the gsplat render
are shared with the other models (guidance/common/gaussians.py).
"""
import json

import numpy as np

from guidance.common.gaussians import SH_C0, quat_to_matrix, read_asset, rotation_between  # noqa: F401 (rotation_between: ground_guide)
from guidance.common.gaussians import render as render_gaussians

SOLAR_W, SOLAR_H = 864, 480       # SolarWM video size
PHOTO_W, PHOTO_H = 960, 540       # input image size the placement was fitted at
PLACE_W, PLACE_H = 768, 480       # size of the placement camera `Ku`


def load_asset(asset_path, placement_path):
    """The 3D asset placed where the input image shows the object, in the input camera's axes.

    Returns a dict: means `mu` and covariances `cov` (input-camera axes), `opacity`, `colour` (0-1), the
    object centre `ctr`, the object's up direction `up` (None if the placement has none) and the placement
    intrinsics `Ku`."""
    g = read_asset(asset_path)
    p = json.load(open(placement_path))
    A, b = np.array(p["A"]), np.array(p["b"])
    opacity = 1 / (1 + np.exp(-g["op"]))
    colour = np.clip(0.5 + SH_C0 * g["fdc"], 0, 1)
    R = quat_to_matrix(g["q"])
    cov_raw = np.einsum("nij,nj,nkj->nik", R, np.exp(g["ls"]) ** 2, R)
    return {"mu": g["xyz"] @ A.T + b, "cov": np.einsum("ij,njk,lk->nil", A, cov_raw, A), "opacity": opacity, "colour": colour,
            "ctr": np.array(p["centre_cam"]), "up": np.array(p["up_cam"], float) if "up_cam" in p else None,
            "Ku": np.array(p["Ku"])}


def solarwm_lens(intrinsics):
    """SolarWM's normalised intrinsics (fx/W, fy/H, cx/W, cy/H) of frame 0 -> pixel fx, fy, cx, cy at 864 x 480."""
    kn = intrinsics[0]
    return kn[0] * SOLAR_W, kn[1] * SOLAR_H, kn[2] * SOLAR_W, kn[3] * SOLAR_H


def orbit_centre_depth(c2w):
    """Distance from camera 0 to the mean of all camera centres.

    For the closed 81-pose circle (first and last pose at the same place) this is 80/81 of its radius."""
    return float(np.linalg.norm(c2w[:, :3, 3].mean(0) - c2w[0, :3, 3]))


def into_camera0(asset, lens, depth):
    """Move the placed asset into a SolarWM camera 0 by one similarity.

    The object centre goes onto the same pixel ray (input image 960 x 540 -> SolarWM 864 x 480: scale 0.9
    and a centred crop) at the given depth, and a uniform scale keeps the object's size in pixels.
    `lens` is (fx, fy, cx, cy) in SolarWM pixels. Returns means and covariances in camera-0 axes, the scale,
    the up direction in camera-0 axes and the centre pixel."""
    fx, fy, cx, cy = lens
    Ku, ctr, mu, cov = asset["Ku"], asset["ctr"], asset["mu"], asset["cov"]
    mag = (SOLAR_W / PHOTO_W) * (PHOTO_H / SOLAR_H)
    uc = Ku[0, 0] * ctr[0] / ctr[2] + Ku[0, 2]
    vc = Ku[1, 1] * ctr[1] / ctr[2] + Ku[1, 2]
    Xp = uc / (PLACE_H / PHOTO_H) + (PHOTO_W - PLACE_W / (PLACE_H / PHOTO_H)) / 2      # placement pixel -> input-image pixel
    Yp = vc / (PLACE_H / PHOTO_H)
    sw = SOLAR_W / PHOTO_W
    um, vm = Xp * sw, (Yp - (PHOTO_H - SOLAR_H / sw) / 2) * sw                          # input-image pixel -> SolarWM pixel
    Cm = np.array([(um - cx) / fx * depth, (vm - cy) / fy * depth, depth])
    k = mag * Ku[0, 0] / fx * depth / ctr[2]
    Rr = rotation_between(ctr, Cm)
    mu_m = Cm + k * (mu - ctr) @ Rr.T
    cov_m = (k ** 2) * np.einsum("ij,njk,lk->nil", Rr, cov, Rr)
    up_m = None
    if asset["up"] is not None:
        up_m = Rr @ asset["up"]
        up_m /= np.linalg.norm(up_m)
    return mu_m, cov_m, k, up_m, (um, vm)


def to_world(mu_c, cov_c, c2w0):
    """Camera-0 axes -> world axes of the camera path (c2w0 = camera 0's camera-to-world matrix)."""
    R0, t0 = c2w0[:3, :3], c2w0[:3, 3]
    return mu_c @ R0.T + t0, np.einsum("ij,njk,lk->nil", R0, cov_c, R0)


def render(mu, cov, opacity, colour, w2c, lens, depth=False, width=SOLAR_W, height=SOLAR_H, device="cuda", chunk=9):
    """Render the Gaussians (world axes) for every world-to-camera matrix in `w2c`, with SolarWM's lens (fx, fy, cx, cy).

    Returns rgb (n, H, W, 3) as float32 0-255 (colour divided by alpha), alpha (n, H, W) float32 0-1, and with
    depth=True the expected depth (n, H, W)."""
    fx, fy, cx, cy = lens
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    return render_gaussians(mu, cov, opacity, colour, w2c, K, width, height, device=device, chunk=chunk, depth=depth)
