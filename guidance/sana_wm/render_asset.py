"""SANA-WM step 3: render the placed 3D asset along the guided camera path.

The 3D asset (Gaussian PLY) is placed where the input image shows the object by the map x -> A x + b of placement.json
(SANA-WM's camera 0, OpenCV axes). It is moved to SANA-WM's world with the benchmark's first camera and rendered with
gsplat from the 481 cameras of camera_path.npy, at 1280 x 704 with SANA-WM's lens, 8 cameras per call.

Inputs:  --asset (asset.ply), --placement (placement.json), --image (input image, for SANA-WM's crop), --intrinsics,
         --benchmark_path, --camera_path (camera_path.py)
Outputs: <out>/asset_render.npz   rgb (481, 704, 1280, 3) uint8, colour divided by coverage; alpha (481, 704, 1280) uint8
         <out>/asset_points.npz   mu_c: centres (camera-0 axes, float32) and opa: opacities of the Gaussians with
                                  opacity > 0.3 (used for the ground contact in build_guide.py)
Command line:
  python -m guidance.sana_wm.render_asset --asset asset.ply --placement placement.json --image IN.png \
      --intrinsics intrinsics.npy --benchmark_path orbit.npy --camera_path work/<video>/camera_path.npy --out work/<video>
Needs one GPU (gsplat).
"""
import argparse
import os

import numpy as np

from guidance.common.gaussians import SH_C0, quat_to_matrix, read_asset
from guidance.common.gaussians import render as render_gaussians
from guidance.sana_wm.common import (HEIGHT, NUM_FRAMES, WIDTH, load_benchmark_path, load_camera_path, load_placement,
                                     sana_crop, sana_lens)


def place_asset(asset, A, b):
    """Centres, covariances (camera-0 axes), opacities and colours of the placed asset, and the opacity > 0.3 subset."""
    opa = 1 / (1 + np.exp(-asset["op"]))
    keep = opa > 0.3
    col = np.clip(0.5 + SH_C0 * asset["fdc"], 0, 1)
    Rg = quat_to_matrix(asset["q"])
    cov_raw = np.einsum("nij,nj,nkj->nik", Rg, np.exp(asset["ls"]) ** 2, Rg)
    mu_c = asset["xyz"] @ A.T + b
    cov_c = np.einsum("ij,njk,lk->nil", A, cov_raw, A)
    return mu_c, cov_c, opa, col, keep


def render(mu_c, cov_c, opa, col, benchmark_c2w, path_c2w, lens, device="cuda"):
    """gsplat renders of the placed asset from every camera of the path: rgb and alpha as uint8."""
    fx, fy, cx, cy = lens
    R0, t0 = benchmark_c2w[0, :3, :3], benchmark_c2w[0, :3, 3]
    w2c = np.linalg.inv(path_c2w)[:NUM_FRAMES]
    mu_w = mu_c @ R0.T + t0
    cov_w = np.einsum("ij,njk,lk->nil", R0, cov_c, R0)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    return render_gaussians(mu_w, cov_w, opa, col, w2c, K, WIDTH, HEIGHT, device=device, chunk=8, as_uint8=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--asset", required=True)
    ap.add_argument("--placement", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--benchmark_path", required=True)
    ap.add_argument("--camera_path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--points_only", action="store_true", help="write asset_points.npz only (no GPU needed)")
    a = ap.parse_args()
    _, size = sana_crop(a.image)
    lens = sana_lens(a.intrinsics, size)
    c2w = load_benchmark_path(a.benchmark_path)
    path = load_camera_path(a.camera_path, c2w)
    A, b = load_placement(a.placement)
    mu_c, cov_c, opa, col, keep = place_asset(read_asset(a.asset), A, b)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "asset_points.npz"), mu_c=mu_c[keep].astype(np.float32), opa=opa[keep].astype(np.float32))
    if a.points_only:
        return
    rgb, alpha = render(mu_c, cov_c, opa, col, c2w, path, lens)
    np.savez_compressed(os.path.join(a.out, "asset_render.npz"), rgb=rgb, alpha=alpha)
    print(f"rendered {NUM_FRAMES} frames; asset covers {float((alpha[0] > 127).mean()):.3f} of the input view")


if __name__ == "__main__":
    main()
