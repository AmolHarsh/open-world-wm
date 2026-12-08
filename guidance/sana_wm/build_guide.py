"""SANA-WM step 4: the guide video = the 3D asset rendered into the model's own scene without the original object.

Scene layer: frame t >= 1 is frame t of SANA-WM's scene video (step 1: SANA-WM's own run from the object-free image and
the scene caption along the same camera path). Frame 0 is SANA-WM's crop of the input image.
Ground contact (only when the ground rule of camera_path.py finds a ground, and unless --no_ground_contact):
  1. the input image is lifted to 3D with its depth map (scaled so that the object's median depth equals the depth of
     the mean camera centre); the object region (mask dilated by 25 px) gets its disparity by Telea inpainting;
  2. the ground plane is fitted as in camera_path.py; ground pixels (plane inliers outside the object region) and the
     object region where the plane is hit first are put exactly on the plane;
  3. the lifted scene and the plane are scaled about camera 0 so that the plane passes through the asset's lowest
     points (0.5th percentile of the heights of the Gaussian centres with opacity > 0.3); the asset itself is not moved;
  4. a soft contact shadow: flat Gaussian discs on the plane under the asset's lowest 6 % (radius 4.5 %, opacity 0.10)
     and lowest 30 % (radius 11 %, opacity 0.025) of its height (at most 15000 each, seed 1), rendered with gsplat along
     the path with the lifted scene; where the lifted scene is in front of the shadow there is none; the scene layer is
     darkened by 0.55 x the shadow's coverage.
The rendered asset is then laid over the scene layer with its alpha. Latent cells (8 frames x 32 x 32 px): `cells` marks
the cells the asset covers (alpha > 127) in slot k = frames 8k-7 .. 8k; `cells_full` marks every cell of slots 1..60
(slot 0, the input frame, is never held).

Inputs:  --image (input image), --intrinsics, --benchmark_path, --camera_path, --depth, --mask, --scene_video,
         --asset_render and --asset_points (render_asset.py)
Outputs: <out>/guide.npz (frames (481, 704, 1280, 3) uint8, cells and cells_full (61, 22, 40) bool), <out>/ground.json
Command line:
  python -m guidance.sana_wm.build_guide --image IN.png --intrinsics intrinsics.npy --benchmark_path orbit.npy \
      --camera_path work/<video>/camera_path.npy --depth depth.npy --mask object_mask.npz \
      --scene_video work/<video>/scene_generated.mp4 --asset_render work/<video>/asset_render.npz \
      --asset_points work/<video>/asset_points.npz --out work/<video> [--no_ground_contact]
Runs on a CPU; the contact shadow (only with a ground contact) needs one GPU (gsplat).
"""
import argparse
import json
import os

import cv2
import numpy as np

from guidance.sana_wm.common import (CAMERA_UP, HEIGHT, LATENT_H, LATENT_T, LATENT_W, NUM_FRAMES, WIDTH, angle_deg,
                                     ground_found, ground_plane, load_benchmark_path, load_camera_path, orbit_depth,
                                     pixel_rays, sana_crop, sana_lens)
from guidance.common.video import iter_video


def lifted_scene(depth, mask, D):
    """Depth of the lifted input image (object region filled by Telea inpainting of the disparity), the object region
    and the depth scale s (object median depth -> D)."""
    reg = cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    disp = (1.0 / np.maximum(depth, 1e-3)).astype(np.float32)
    dmax = float(disp[~reg].max())
    d16 = (disp / dmax * 65535).astype(np.uint16)
    dfill = cv2.inpaint(d16, reg.astype(np.uint8) * 255, 15, cv2.INPAINT_TELEA).astype(np.float64) / 65535 * dmax
    z = 1.0 / np.maximum(np.where(reg, dfill, disp), 1e-6)
    s = D / float(np.median(depth[mask]))
    return z * s, reg, s


def ground_contact(z, reg, depth, s, lens, mu_o, enabled):
    """Steps 2-4 of the module docstring in camera-0 axes. Returns the new scene depth, the shadow discs
    (centres, covariances, opacities) or None, and a report."""
    rays, vv = pixel_rays(*lens)
    zr = depth * s
    sel = (~reg) & (vv - 0.5 > 0.55 * HEIGHT) & np.isfinite(zr) & (zr > 0)
    cf, ng, fit, thr = ground_plane(rays * zr[..., None], sel)
    rep = {"ground_fit": fit, "normal_cam0": ng.tolist(), "normal_deg_from_camera_up": angle_deg(ng, CAMERA_UP)}
    on = ground_found(fit, ng) and enabled
    rep["grounded"] = bool(on)
    if not on:
        return z, None, rep
    rn = rays @ ng
    zpl = np.where(rn < -1e-9, (cf @ ng) / np.minimum(rn, -1e-9), np.inf)      # depth of the plane along each pixel's ray
    hgt = (rays * z[..., None] - cf) @ ng
    on_g = (~reg) & np.isfinite(zpl) & (np.abs(hgt) < thr)                      # ground pixels (plane inliers)
    on_r = reg & np.isfinite(zpl) & (zpl < z)                                   # object region where the plane is hit first
    z = np.where(on_g | on_r, zpl, z)
    h_o = (mu_o - cf) @ ng
    lo = float(np.percentile(h_o, 0.5))
    Ho = float(np.percentile(h_o, 99.5) - lo)
    dcam = float(-(cf @ ng))
    fsc = (dcam - lo) / dcam
    assert 0.5 < fsc < 1.6, f"scene scale {fsc:.3f} out of range"
    z = z * fsc
    cf = cf * fsc
    h2 = (mu_o - cf) @ ng
    rs = np.random.default_rng(1)
    parts = []
    for band, rad, op in ((0.06, 0.045, 0.10), (0.30, 0.11, 0.025)):
        F = mu_o[h2 < band * Ho]
        F = F[rs.choice(len(F), min(15000, len(F)), replace=False)] if len(F) else F
        F = F - ((F - cf) @ ng)[:, None] * ng[None] + 0.004 * Ho * ng[None]
        cov = (rad * Ho) ** 2 * (np.eye(3) - np.outer(ng, ng)) + (0.002 * Ho) ** 2 * np.outer(ng, ng)
        parts.append((F, np.repeat(cov[None], len(F), 0), np.full(len(F), op)))
    shadow = tuple(np.concatenate([p[i] for p in parts]) for i in range(3))
    rep.update(object_height=Ho, lowest_points_over_ground_before=lo, scene_scale=fsc, shadow_discs=int(len(shadow[0])),
               snapped_ground_px=int(on_g.sum()), snapped_region_px=int(on_r.sum()))
    return z, shadow, rep


class ShadowRenderer:
    """gsplat renders of the lifted scene (coverage and expected depth) and of the shadow discs; returns the darkening."""

    def __init__(self, crop, z, shadow, benchmark_c2w, path_c2w, lens, device="cuda"):
        import torch
        self.torch, self.dev = torch, device
        fx, fy, cx, cy = lens
        vv, uu = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64) + 0.5
        P0 = np.stack([(uu - cx) / fx * z, (vv - cy) / fy * z, z], -1).reshape(-1, 3)
        R0, t0 = benchmark_c2w[0, :3, :3], benchmark_c2w[0, :3, 3]
        Pw = P0 @ R0.T + t0
        sc = (0.8 * z / fx).reshape(-1)                                         # one Gaussian per pixel, 0.8 px wide
        f32 = dict(dtype=torch.float32, device=device)
        self.scene = (torch.tensor(Pw, **f32), torch.tensor(np.stack([sc] * 3, 1), **f32),
                      torch.tensor(crop.reshape(-1, 3) / 255.0, **f32))         # colours are not used (coverage and depth only)
        self.quats = torch.zeros(len(Pw), 4, device=device)
        self.quats[:, 0] = 1
        Fw = shadow[0] @ R0.T + t0
        Cw = np.einsum("ij,njk,lk->nil", R0, shadow[1], R0)
        self.disc = (torch.tensor(Fw, **f32), torch.tensor(Cw, **f32), torch.tensor(shadow[2], **f32),
                     torch.ones(len(Fw), 3, device=device))
        self.K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], **f32)
        self.w2c = np.linalg.inv(path_c2w)

    def darkening(self, ids):
        from gsplat import rasterization
        torch = self.torch
        vm = torch.tensor(self.w2c[ids], dtype=torch.float32, device=self.dev)
        Ks = self.K[None].expand(len(ids), 3, 3)
        mt, st, ct = self.scene
        with torch.no_grad():
            img, al, _ = rasterization(mt, self.quats, st, torch.ones(len(mt), device=self.dev), ct, vm, Ks, WIDTH, HEIGHT,
                                       near_plane=0.05, packed=False, rasterize_mode="antialiased", render_mode="RGB+ED")
            simg, sal, _ = rasterization(self.disc[0], None, None, self.disc[2], self.disc[3], vm, Ks, WIDTH, HEIGHT,
                                         covars=self.disc[1], near_plane=0.05, packed=False, rasterize_mode="antialiased",
                                         render_mode="RGB+ED")
            sdep, sa = simg[..., 3], sal[..., 0].clamp(0, 1)
            front = (al[..., 0] > 0.5) & (img[..., 3] < sdep * 0.97)           # the scene is in front of the shadow
            return (0.55 * sa * (~front)).cpu().numpy()[..., None]


def build(crop, scene, rgb, alpha, shadow_renderer=None):
    """Guide frames and latent cells."""
    frames = np.zeros((NUM_FRAMES, HEIGHT, WIDTH, 3), np.uint8)
    frames[0] = crop
    for a0 in range(1, NUM_FRAMES, 8):
        ids = list(range(a0, min(NUM_FRAMES, a0 + 8)))
        dark = shadow_renderer.darkening(ids) if shadow_renderer is not None else None
        for k, t in enumerate(ids):
            sc = scene[t].astype(np.float32)
            if dark is not None:
                sc = sc * (1 - dark[k])
            a_ = alpha[t][..., None].astype(np.float32) / 255
            frames[t] = (a_ * rgb[t] + (1 - a_) * sc).round().clip(0, 255).astype(np.uint8)
    obj = alpha > 127
    cells = np.zeros((LATENT_T, LATENT_H, LATENT_W), bool)
    for k in range(1, LATENT_T):
        cells[k] = obj[8 * (k - 1) + 1: 8 * k + 1].any(0).reshape(LATENT_H, 32, LATENT_W, 32).any((1, 3))
    full = np.ones((LATENT_T, LATENT_H, LATENT_W), bool)
    full[0] = False
    return frames, cells, full


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("image", "intrinsics", "benchmark_path", "camera_path", "depth", "mask", "scene_video", "asset_render",
              "asset_points", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--no_ground_contact", action="store_true", help="keep the scene as it is even when a ground is found")
    a = ap.parse_args()
    crop, size = sana_crop(a.image)
    lens = sana_lens(a.intrinsics, size)
    c2w = load_benchmark_path(a.benchmark_path)
    path = load_camera_path(a.camera_path, c2w)
    depth = np.load(a.depth).astype(np.float64)
    mask = np.load(a.mask)["MASK"].astype(bool)
    z, reg, s = lifted_scene(depth, mask, orbit_depth(c2w))
    mu_o = np.load(a.asset_points)["mu_c"].astype(np.float64)
    z, shadow, rep = ground_contact(z, reg, depth, s, lens, mu_o, not a.no_ground_contact)
    R = np.load(a.asset_render)
    rgb, alpha = R["rgb"], R["alpha"]
    assert rgb.shape == (NUM_FRAMES, HEIGHT, WIDTH, 3)
    scene = [cv2.resize(f, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA) for f in iter_video(a.scene_video)]
    assert len(scene) == NUM_FRAMES, len(scene)
    sr = ShadowRenderer(crop, z, shadow, c2w, path, lens) if shadow is not None else None
    frames, cells, full = build(crop, scene, rgb, alpha, sr)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "guide.npz"), frames=frames, cells=cells, cells_full=full)
    with open(os.path.join(a.out, "ground.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(f"guide written; ground contact {'on' if shadow is not None else 'off'}; asset cells per slot {cells[1:].sum((1, 2)).mean():.1f}")


if __name__ == "__main__":
    main()
