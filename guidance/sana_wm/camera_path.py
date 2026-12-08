"""SANA-WM step 2: the camera path of the guided video.

SANA-WM's benchmark orbit turns about the input camera's own up axis. When the input image shows a ground, the guided
video instead turns about the ground's normal through the same orbit centre (a level circle: the camera keeps its height
and pitch above the ground), with the same start camera and the same turn angle per frame. The ground rule:
  ground = the dominant plane of the lower image (rows below 55 % of the height), the object excluded (its mask in
           SANA-WM's crop dilated by 25 px), from the depth map scaled so that the object's median depth equals the
           depth of the mean camera centre; RANSAC as in common.ground_plane;
  level  = at least half of the points lie on the plane and its normal is within 60 deg of the camera's up;
           otherwise (space, sky, water without a plane) the benchmark orbit is kept.
The orbit centre is half-way to the 180-deg camera. The construction is checked by rebuilding the benchmark orbit from
its own axis first.

Inputs:  --image (input image, for SANA-WM's crop), --intrinsics, --benchmark_path (481 x 4 x 4),
         --depth (depth of SANA-WM's crop, depth.py), --mask (object mask in SANA-WM's crop, npz key MASK)
Outputs: <out>/camera_path.npy (481 OpenCV camera-to-world matrices, float64) and <out>/camera_path.json
Command line:
  python -m guidance.sana_wm.camera_path --image IN.png --intrinsics intrinsics.npy --benchmark_path orbit.npy \
      --depth depth.npy --mask object_mask.npz --out work/<video>
Runs on a CPU.
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from guidance.sana_wm.common import (CAMERA_UP, HEIGHT, angle_deg, ground_found, ground_plane, load_benchmark_path,
                                     pixel_rays, sana_crop, sana_lens)


def rot(axis, th):
    a = axis / np.linalg.norm(axis)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def camera_path(c2w, depth, mask, lens):
    """The guided camera path and a small report (see the module docstring)."""
    fx, fy, cx, cy = lens
    n = len(c2w)
    C0w = c2w[0]
    L = np.linalg.inv(C0w) @ c2w                                   # every pose in camera-0 coordinates
    ctr = L[(n - 1) // 2, :3, 3] / 2.0                             # orbit centre: half-way to the 180-deg camera
    D = float(ctr[2])
    # the benchmark's turn axis and per-frame angles
    rv = Rotation.from_matrix(L[:, :3, :3]).as_rotvec()
    an = np.linalg.norm(rv, axis=1)
    k = (an > np.deg2rad(5)) & (an < np.deg2rad(175))
    ab = rv[k] / an[k, None]
    ab = ab * np.sign(ab @ ab[0])[:, None]
    ab = ab.mean(0)
    ab /= np.linalg.norm(ab)
    th = np.unwrap(np.array([np.arctan2(ab @ np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2,
                                        (np.trace(R) - 1) / 2) for R in L[:, :3, :3]]))

    def build(axis, sgn):
        out = np.zeros_like(L)
        for i in range(n):
            Rw = rot(axis, sgn * th[i])
            out[i] = np.eye(4)
            out[i, :3, :3] = Rw
            out[i, :3, 3] = Rw @ (-ctr) + ctr
        return out

    Lb = build(ab, 1.0)
    rot_err = float(np.degrees(np.max([np.arccos(np.clip((np.trace(Lb[i, :3, :3].T @ L[i, :3, :3]) - 1) / 2, -1, 1))
                                       for i in range(n)])))
    pos_err = float(np.max(np.linalg.norm(Lb[:, :3, 3] - L[:, :3, 3], axis=1)) / D)
    assert rot_err < 0.05 and pos_err < 1e-3, "the benchmark path is not a pure turn about one axis through the orbit centre"

    # ground of the input image, object excluded
    D2 = float((np.linalg.inv(C0w) @ np.append(c2w[:, :3, 3].mean(0), 1.0))[2])
    objd = cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    z = depth * (D2 / float(np.median(depth[mask])))
    rays, vv = pixel_rays(fx, fy, cx, cy)
    P = rays * z[..., None]
    sel = (~objd) & (vv - 0.5 > 0.55 * HEIGHT) & np.isfinite(z) & (z > 0)
    cf, ng, fit, _ = ground_plane(P, sel)
    level = ground_found(fit, ng)
    sgn = 1.0 if ab @ ng > 0 else -1.0
    Lv = build(ng, sgn) if level else L.copy()
    out = np.einsum("ij,njk->nik", C0w, Lv)
    assert np.abs(out[0] - c2w[0]).max() < 1e-9
    report = {"level": bool(level), "ground_fit": fit, "ground_normal_cam0": ng.tolist(),
              "normal_deg_from_camera_up": angle_deg(ng, CAMERA_UP), "turn_axis_cam0": (ng * sgn if level else ab).tolist(),
              "orbit_centre_cam0": ctr.tolist()}
    return out, report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--image", required=True)
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--benchmark_path", required=True)
    ap.add_argument("--depth", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _, size = sana_crop(a.image)
    lens = sana_lens(a.intrinsics, size)
    c2w = load_benchmark_path(a.benchmark_path)
    depth = np.load(a.depth).astype(np.float64)
    mask = np.load(a.mask)["MASK"].astype(bool)
    assert depth.shape == mask.shape == (HEIGHT, 1280), (depth.shape, mask.shape)
    path, report = camera_path(c2w, depth, mask, lens)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "camera_path.npy"), path)
    with open(os.path.join(a.out, "camera_path.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"{'level circle' if report['level'] else 'benchmark orbit kept'} (ground fit {report['ground_fit']:.2f}, "
          f"normal {report['normal_deg_from_camera_up']:.1f} deg from the camera's up)")


if __name__ == "__main__":
    main()
