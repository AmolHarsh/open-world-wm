"""Stage 2 (GPU): render the 3D asset along SolarWM's own camera path.

The 3D asset, placed where the input image shows the object, is moved into SolarWM's camera 0 by one
similarity: its centre goes onto the same pixel ray, at the distance from camera 0 to the mean of all
camera centres, and a uniform scale keeps its size in pixels. It is then rendered with gsplat for every
frame of SolarWM's camera path, at 864 x 480.

Inputs: asset.ply and placement.json (guidance assets), camera.npz and intrinsics.npy of the SolarWM sample
(make_entry.py).
Output: render.npz with rgb (81, 480, 864, 3) uint8 and alpha (81, 480, 864) float16.

    python -m guidance.solarwm.render_asset --asset assets/OBJECT/asset.ply --placement solarwm/OBJECT/placement.json \
        --camera WORK/camera.npz --intrinsics WORK/intrinsics.npy --out WORK/render.npz
"""
import argparse

import numpy as np

from guidance.solarwm import gaussians as gs


def asset_along_path(asset_path, placement_path, camera_path, intrinsics_path):
    """World-axes Gaussians of the asset for SolarWM's camera path, the lens, the world-to-camera matrices, scale and depth."""
    asset = gs.load_asset(asset_path, placement_path)
    c2w = np.load(camera_path)["c2w"].astype(np.float64)
    lens = gs.solarwm_lens(np.load(intrinsics_path))
    depth = gs.orbit_centre_depth(c2w)
    mu_m, cov_m, k, _, _ = gs.into_camera0(asset, lens, depth)
    mu_w, cov_w = gs.to_world(mu_m, cov_m, c2w[0])
    return asset, mu_w, cov_w, lens, np.linalg.inv(c2w), k, depth


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--asset", required=True)
    ap.add_argument("--placement", required=True)
    ap.add_argument("--camera", required=True, help="camera.npz of the SolarWM sample (c2w)")
    ap.add_argument("--intrinsics", required=True, help="intrinsics.npy of the SolarWM sample")
    ap.add_argument("--out", required=True, help="render.npz")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    asset, mu_w, cov_w, lens, w2c, k, depth = asset_along_path(a.asset, a.placement, a.camera, a.intrinsics)
    rgb, alpha = gs.render(mu_w, cov_w, asset["opacity"], asset["colour"], w2c, lens, device=a.device)
    np.savez_compressed(a.out, rgb=rgb.round().clip(0, 255).astype(np.uint8), alpha=alpha.astype(np.float16))
    print(f"orbit-centre depth {depth:.3f}, uniform scale {k:.4f}; object cover f10/20/30/40 "
          f"{[round(float((alpha[t] > 0.5).mean()), 3) for t in (10, 20, 30, 40)]}")


if __name__ == "__main__":
    main()
