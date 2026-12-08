"""Stage 3. Place the 3D asset in RealCam-I2V's own metric scene and make the camera circle around it.

For one object:
  1. Ground: a RANSAC plane through RealCam-I2V's depth of the input image with the object erased (stage 2), fitted in a
     band round the asset's footprint (or in the lower part of the image). It gives the up direction and the camera
     height. Objects with no ground in the input image use the camera's up direction.
  2. Upright refit: the 3D asset, at its pose in the input camera, is turned about its centre so that its up direction
     is the ground's. Its heading (within a small window), scale and shift are then refitted to the input image's object
     mask by outline IoU (gsplat silhouettes).
  3. The asset is carried into RealCam-I2V's camera 0 at the trajectory distance of 7 by one similarity, then scaled
     about the camera until its lowest points touch the ground, so the picture from the input view does not change.
  4. Camera circle: a level circle about the vertical line through the asset's centre, with the camera height and pitch
     of the input view. Three camera files are written: a quarter turn to the right and one to the left (81 poses 1.125
     degrees apart, for the model's own scene) and the full orbit (the benchmark's 81 angles, for the guided video).
     The poses are written in the coordinates of camera 0, so the first pose is the identity.
  5. Renders along the orbit (gsplat): the asset (colour and alpha) and, for an object on the ground, its contact shadow.

Inputs (from videos.json and the guidance assets folder): the asset .ply, its initial pose (initial_pose.json: A, b,
centre_cam, Ku), the input image's object mask, the asset's footprint in RealCam-I2V's frame, and <work>/<object>/depth.npz.
Outputs in <work>/<object>/: level.json, cameras/quarter_right.txt, cameras/quarter_left.txt, cameras/orbit.txt,
asset_orbit.npz (rgb, alpha), shadow_orbit.npz (alpha), when the object has a shadow.

Command (one GPU for gsplat):
  python -m guidance.realcam_i2v.place --object ID_red_car --assets guidance_assets --work work/realcam_i2v \
      --orbit_file <the benchmark's RealCam-I2V camera file>
"""
import argparse
import json
import os

import cv2
import numpy as np

from ..common.gaussians import quat_to_matrix, read_asset, render, rotation_between
from . import common as C

UP_CAM = np.array([0.0, -1.0, 0.0])      # camera y points down


def load_mask(path):
    """A binary mask from a .png (non-zero = inside) or an .npz with key 'mask'."""
    if path.endswith(".npz"):
        return np.load(path)["mask"]
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 0


# ---------------------------------------------------------------- 1) ground
def fit_ground(depth, intr, footprint, opt):
    """RANSAC plane through the depth of the erased input image. Returns (up, camera height, fit share)."""
    D = depth.astype(np.float64)
    fx, fy, cx, cy = intr
    g = opt.get("ground", {})
    if g.get("region") == "none":                       # no ground in the input image: camera up, nominal 1.5 m
        return UP_CAM.copy(), 1.5, 0.0
    thr = float(g.get("threshold", 0.02))
    band = np.zeros((C.H, C.W), bool)
    if g.get("region") == "lower":                     # the dominant plane below the horizon
        band[int(0.45 * C.H):, :] = True
    else:                                              # a band round the asset's footprint
        ys, xs = np.nonzero(footprint)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        w, h = x1 - x0, y1 - y0
        band[max(0, y1 - int(0.35 * h)): min(C.H, y1 + int(0.5 * h) + 40), max(0, x0 - w // 2): min(C.W, x1 + w // 2)] = True
    vv, uu = np.nonzero(band)
    Pg = np.stack([(uu - cx) / fx * D[vv, uu], (vv - cy) / fy * D[vv, uu], D[vv, uu]], 1)
    rng = np.random.default_rng(0)
    best = None
    for _ in range(3000):
        i3 = rng.choice(len(Pg), 3, replace=False)
        nn = np.cross(Pg[i3[1]] - Pg[i3[0]], Pg[i3[2]] - Pg[i3[0]])
        ln = np.linalg.norm(nn)
        if ln < 1e-9:
            continue
        nn /= ln
        nn = nn if nn[1] < 0 else -nn                  # n . X + d0 = 0 with n pointing up
        d0 = -nn @ Pg[i3[0]]
        if np.degrees(np.arccos(np.clip(-nn[1], -1, 1))) > 45:
            continue
        inl = np.abs(Pg @ nn + d0) < thr * Pg[:, 2]
        c = inl.mean()
        if best is None or c > best[0]:
            best = (c, nn, d0, inl)
    assert best is not None, "no ground plane found"
    fit, n_up, d0, inl = best
    Q = Pg[inl]                                        # refit on the inliers
    cq = Q.mean(0)
    _w, _V = np.linalg.eigh(np.cov((Q - cq).T))
    n_up = _V[:, 0] if _V[1, 0] < 0 else -_V[:, 0]
    d0 = -n_up @ cq
    if g.get("pitch_only"):                            # keep the pitch, drop the sideways roll
        n_up = np.array([0.0, n_up[1], n_up[2]])
        n_up /= np.linalg.norm(n_up)
        d0 = float(np.median(-(Pg[inl] @ n_up)))
    if g.get("level_camera"):                          # level camera; height from the depth at the footprint's lowest rows
        yy_, xx_ = np.nonzero(footprint)
        yb = yy_.max()
        fsel = yy_ >= yb - max(3, int(0.03 * (yb - yy_.min())))
        n_up = UP_CAM.copy()
        d0 = float(np.median((yy_[fsel] - cy) / fy * D[yy_[fsel], xx_[fsel]]))
        fit = 0.0
    return n_up, float(d0), float(fit)


def on_ground(opt):
    return opt.get("ground", {}).get("region") != "none"


# ---------------------------------------------------------------- 2) the asset and its covariances
def asset_arrays(G):
    opa = 1 / (1 + np.exp(-G["op"]))
    col = np.clip(0.5 + C.SH_C0 * G["fdc"], 0, 1)
    Rg = quat_to_matrix(G["q"])
    Sg = np.exp(G["ls"])
    cov_raw = np.einsum("nij,nj,nkj->nik", Rg, Sg ** 2, Rg)
    return opa, col, cov_raw


def loose_pieces(G):
    """Gaussians outside the asset's largest 26-connected piece (voxel grid at 1 % of the asset's size, opacity > 0.05)."""
    from scipy import ndimage
    xyz = G["xyz"]
    opa = 1 / (1 + np.exp(-G["op"]))
    lo, hi = np.percentile(xyz, 0.1, 0), np.percentile(xyz, 99.9, 0)
    vs = 0.01 * np.linalg.norm(hi - lo)
    vis = opa > 0.05
    ijk = np.floor((xyz - xyz.min(0)) / vs).astype(int)
    grid = np.zeros(ijk.max(0) + 1, bool)
    grid[tuple(ijk[vis].T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    gl = lab[tuple(ijk.T)]
    sizes = np.bincount(gl[vis], minlength=n + 1)
    sizes[0] = 0
    main = sizes.argmax()
    return (gl != main) & (gl != 0)


class Silhouettes:
    """gsplat silhouettes of the asset in the 960 x 540 fitting view (focal 1.125 x Ku, the 90-degree lens RealCam-I2V assumes)."""

    def __init__(self, G, cov_raw, opa, col, Ku, mask960):
        import torch
        self.torch = torch
        dev = "cuda"
        self.fP = 1.125 * Ku[0, 0]
        self.KP = torch.tensor([[[self.fP, 0, 480.0], [0, self.fP, 270.0], [0, 0, 1]]], dtype=torch.float32, device=dev)
        self.I4 = torch.eye(4, device=dev)[None]
        self.xyz = torch.tensor(G["xyz"], dtype=torch.float32, device=dev)
        self.cov = torch.tensor(cov_raw, dtype=torch.float32, device=dev)
        self.op = torch.tensor(opa, dtype=torch.float32, device=dev)
        self.col = torch.tensor(col, dtype=torch.float32, device=dev)
        self.pm = mask960
        self.dev = dev

    def iou(self, A_, b_):
        from gsplat import rasterization
        torch = self.torch
        At = torch.tensor(A_, dtype=torch.float32, device=self.dev)
        bt = torch.tensor(b_, dtype=torch.float32, device=self.dev)
        with torch.no_grad():
            _, al, _ = rasterization(self.xyz @ At.T + bt, None, None, self.op, self.col, self.I4, self.KP, 960, 540,
                                     covars=At @ self.cov @ At.T, near_plane=0.05, packed=False)
        sl = (al[0, ..., 0] > 0.5).cpu().numpy()
        return float((sl & self.pm).sum() / max(1, (sl | self.pm).sum())), sl


def upright_refit(A, b, ctr, n_up, sil, opt):
    """Turn the asset upright on the ground, then refit heading, scale and shift by outline IoU. Returns A, b, ctr, info."""
    up_c = A @ UP_CAM
    up_c /= np.linalg.norm(up_c)
    R_tip = rotation_between(up_c, n_up, opposite="identity")
    tilt = float(np.degrees(np.arccos(np.clip(up_c @ n_up, -1, 1))))
    A1 = R_tip @ A
    b1 = ctr + R_tip @ (b - ctr)
    info = {"upright_turn_deg": tilt, "heading_deg": 0.0, "scale": 1.0}
    if not opt.get("refit", True):                     # keep the initial pose exactly
        return A, b, ctr, info
    if tilt <= 1.0:
        return A1, b1, ctr, info
    mcy, mcx = [float(v) for v in np.argwhere(sil.pm).mean(0)]
    zc = float(ctr[2])

    def posed(th, f=1.0, dx=0.0, dy=0.0):              # heading about the up, scale about the centre, shift across the view
        M = f * C.rot_axis(n_up, np.radians(th))
        return M @ A1, ctr + M @ (b1 - ctr) + np.array([dx, dy, 0.0])

    def best_at(th, scales):                           # per heading: best scale, silhouette centroid moved onto the mask's
        best = (-1.0, 1.0, 0.0, 0.0)
        for f in scales:
            _, sl = sil.iou(*posed(th, f))
            if sl.sum() < 50:
                continue
            sy, sx = np.argwhere(sl).mean(0)
            dx, dy = (mcx - sx) * zc / sil.fP, (mcy - sy) * zc / sil.fP
            i_ = sil.iou(*posed(th, f, dx, dy))[0]
            if i_ > best[0]:
                best = (i_, f, dx, dy)
        return best

    hw = int(opt.get("heading_window_deg", 10))
    hs = int(opt.get("heading_step_deg", 2))
    coarse = [(th, best_at(th, (0.85, 0.92, 1.0, 1.08, 1.15))) for th in range(-hw, hw + 1, hs)]
    th0, q0 = max(coarse, key=lambda x: x[1][0])
    fine = [(th, best_at(th, tuple(q0[1] * np.array([0.96, 0.98, 1.0, 1.02, 1.04])))) for th in np.arange(th0 - 2.5, th0 + 2.51, 0.5)]
    thb, qb = max(fine, key=lambda x: x[1][0])
    A, b = posed(thb, *qb[1:])
    ctr = ctr + np.array([qb[2], qb[3], 0.0])
    info.update(heading_deg=float(thb), scale=float(qb[1]), iou=float(qb[0]))
    return A, b, ctr, info


# ---------------------------------------------------------------- 3) into RealCam-I2V's camera 0, then onto the ground
def into_realcam(G, cov_raw, A, b, ctr, Ku, n_up, refit):
    """One similarity into RealCam-I2V's camera 0 with the asset's centre at depth 7 on the ray of its pixel, then (after a
    refit) the small turn that makes its up the ground's. Returns centres, covariances and the centre Cm."""
    mu = G["xyz"] @ A.T + b
    cov = np.einsum("ij,njk,lk->nil", A, cov_raw, A)
    Dd = 7.0
    mag = (1365 / 960) * (540 / 480)
    uc = Ku[0, 0] * ctr[0] / ctr[2] + Ku[0, 2]
    vc = Ku[1, 1] * ctr[1] / ctr[2] + Ku[1, 2]
    Xp, Yp = uc / (480 / 540) + (960 - 768 / (480 / 540)) / 2, vc / (480 / 540)
    um, vm = Xp * (1365 / 960) - (1365 - C.W) // 2, Yp * (768 / 540)
    Cm = np.array([(um - C.CX) / C.FX * Dd, (vm - C.CY) / C.FY * Dd, Dd])
    k = mag * Ku[0, 0] / C.FX * Dd / ctr[2]
    Rr = rotation_between(ctr, Cm, opposite="identity")
    mu_m = Cm + k * (mu - ctr) @ Rr.T
    cov_m = (k ** 2) * np.einsum("ij,njk,lk->nil", Rr, cov, Rr)
    up_m = Rr @ (A @ UP_CAM)
    up_m /= np.linalg.norm(up_m)
    R_al = rotation_between(up_m, n_up, opposite="identity") if refit else np.eye(3)
    mu_al = Cm + (mu_m - Cm) @ R_al.T
    cov_al = np.einsum("ij,njk,lk->nil", R_al, cov_m, R_al)
    return mu_al, cov_al, Cm


def ground_scale(mu_al, opa, n_up, hcam, depth, footprint, opt):
    """Scale about the camera: lowest points onto the ground, or the feet at the depth seen at the footprint's lowest rows."""
    keep = opa > 0.3
    low = float(np.percentile(mu_al[keep] @ n_up, 0.5))
    if opt.get("feet_at_input_depth"):
        D = depth.astype(np.float64)
        yy_, xx_ = np.nonzero(footprint)
        yb = yy_.max()
        fsel = yy_ >= yb - max(3, int(0.03 * (yb - yy_.min())))
        dfeet = float(np.median(D[yy_[fsel], xx_[fsel]]))
        hts = mu_al[keep] @ n_up
        lowpts = mu_al[keep][hts <= np.percentile(hts, 2)]
        s = dfeet / float(np.median(lowpts[:, 2]))
    elif on_ground(opt):
        assert low < 0, "the asset's lowest points are above the camera"
        s = -hcam / low
    else:
        s = 1.0                                        # in the air or in space: the asset stays at depth 7
    top = float(np.percentile(mu_al[keep] @ n_up, 99.5))
    return s, s * (top - low)


# ---------------------------------------------------------------- 5) renders
def orbit_views(n_up, centre, angles):
    return np.array([C.circle_w2c(n_up, centre, th) for th in angles])


def render_asset(mu, cov, opa, col, V):
    """gsplat render of the asset on the world-to-camera matrices V: rgb and alpha as uint8."""
    return render(mu, cov, opa, col, V, np.array([[C.FX, 0, C.CX], [0, C.FY, C.CY], [0, 0, 1]]), C.W, C.H, chunk=9, as_uint8=True)


def render_alpha(mu, cov, opa, V, colour, mode):
    import torch
    from gsplat import rasterization
    dev = "cuda"
    m_ = torch.tensor(mu, dtype=torch.float32, device=dev)
    c_ = torch.tensor(cov, dtype=torch.float32, device=dev)
    o_ = torch.tensor(opa, dtype=torch.float32, device=dev)
    rgb = (torch.ones if colour else torch.zeros)((len(m_), 3), device=dev)
    Kt = torch.tensor([[C.FX, 0, C.CX], [0, C.FY, C.CY], [0, 0, 1]], dtype=torch.float32, device=dev)
    out = np.zeros((len(V), C.H, C.W), np.uint8)
    kw = {"rasterize_mode": "antialiased"} if mode == "antialiased" else {}
    for a in range(0, len(V), 9):
        vm_ = torch.tensor(V[a:a + 9], dtype=torch.float32, device=dev)
        nb = len(vm_)
        with torch.no_grad():
            _, al, _ = rasterization(m_, None, None, o_, rgb, vm_, Kt[None].expand(nb, 3, 3), C.W, C.H, covars=c_,
                                     near_plane=0.05, packed=False, **kw)
        out[a:a + nb] = (al[..., 0].clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
    return out


def contact_splats(mu_rc, n_up, base_h):
    """Contact shadow: centres within 6 % (core) and 30 % (halo) of the asset's height over the ground, at most 15,000 of
    each, flattened onto the ground as discs (sigma 4.5 % / 11 % of the height, opacity 0.10 / 0.025)."""
    hh = mu_rc @ n_up - base_h
    Ho = float(np.percentile(hh, 99.5) - np.percentile(hh, 0.5))
    rs = np.random.default_rng(1)
    parts = []
    for band, rad, op in ((0.06, 0.045, 0.10), (0.30, 0.11, 0.025)):
        F = mu_rc[hh < band * Ho]
        F = F[rs.choice(len(F), min(15000, len(F)), replace=False)] if len(F) else F
        F = F - (F @ n_up - base_h)[:, None] * n_up[None] + 0.004 * Ho * n_up[None]
        cv_ = (rad * Ho) ** 2 * (np.eye(3) - np.outer(n_up, n_up)) + (0.002 * Ho) ** 2 * np.outer(n_up, n_up)
        parts.append((F, np.repeat(cv_[None], len(F), 0), np.full(len(F), op)))
    return (np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts]), np.concatenate([q[2] for q in parts]))


def soft_shadows(mu_rc, cov_rc, opa, n_up, base_h, obj_h):
    """Soft shadow (every Gaussian dropped onto the ground, spread 4 % of the height) and contact shadow (the parts within
    8 % of the height over the ground, spread 1.5 %). Returns [(centres, covariances, opacities)] for 'soft', 'contact'."""
    Pn = np.eye(3) - np.outer(n_up, n_up)
    hgt = mu_rc @ n_up - base_h
    mu_sh = mu_rc - hgt[:, None] * n_up[None]
    out = []
    for k_sp, sel in ((0.04, np.ones(len(mu_rc), bool)), (0.015, hgt < 0.08 * obj_h)):
        cov_s = np.einsum("ij,njk,lk->nil", Pn, cov_rc[sel], Pn) + ((k_sp * obj_h) ** 2) * Pn[None] + 1e-6 * np.outer(n_up, n_up)[None]
        out.append((mu_sh[sel], cov_s, np.clip(opa[sel] * 0.9, 0, 0.99)))
    return out


# ---------------------------------------------------------------- the stage
def place(obj, opt, assets, work, orbit_file):
    W_ = C.work_dir(work, obj)
    dz = np.load(os.path.join(W_, "depth.npz"))
    depth, intr = dz["depth"], dz["intr"]
    assert abs(intr[0] - C.FX) < 1 and abs(intr[2] - C.CX) < 1, intr
    footprint = load_mask(os.path.join(assets, opt["footprint"])) if opt.get("footprint") else None
    n_up, hcam, fit = fit_ground(depth, intr, footprint, opt)

    pl = json.load(open(os.path.join(assets, opt["initial_pose"])))
    A, b, ctr, Ku = np.array(pl["A"]), np.array(pl["b"]), np.array(pl["centre_cam"]), np.array(pl["Ku"])
    G = read_asset(os.path.join(assets, opt["asset"]))
    opa, col, cov_raw = asset_arrays(G)
    refit = opt.get("refit", True)
    sil = None
    if refit:
        pm = cv2.resize(load_mask(os.path.join(assets, opt["object_mask"])).astype(np.uint8), (960, 540),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
        sil = Silhouettes(G, cov_raw, opa, col, Ku, pm)
    A, b, ctr, info = upright_refit(A, b, ctr, n_up, sil, opt)
    mu_al, cov_al, Cm = into_realcam(G, cov_raw, A, b, ctr, Ku, n_up, refit)
    s, obj_h = ground_scale(mu_al, opa, n_up, hcam, depth, footprint, opt)
    mu_rc, cov_rc, P = s * mu_al, (s ** 2) * cov_al, s * Cm
    if opt.get("drop_loose_pieces"):                   # loose pieces out after the fit, so the placement stays as fitted
        dr = loose_pieces(G)
        mu_rc, cov_rc, opa, col = mu_rc[~dr], cov_rc[~dr], opa[~dr], col[~dr]
    keep = opa > 0.3

    # camera circle: about the vertical through the asset's centre, unless videos.json gives the circle
    circ = opt.get("camera_circle", {})
    centre = np.array(circ["centre"], np.float64) if "centre" in circ else P
    up_files = np.array(circ["up"], np.float64) if "up" in circ else n_up
    orbit = C.orbit_angles(orbit_file)
    cams = os.path.join(W_, "cameras")
    os.makedirs(cams, exist_ok=True)
    C.write_camera_file(os.path.join(cams, "quarter_right.txt"), up_files, centre, C.quarter_angles(+1))
    C.write_camera_file(os.path.join(cams, "quarter_left.txt"), up_files, centre, C.quarter_angles(-1))
    C.write_camera_file(os.path.join(cams, "orbit.txt"), up_files, centre, orbit)

    V = orbit_views(n_up, centre, orbit)
    rgb, alpha = render_asset(mu_rc, cov_rc, opa, col, V)
    np.savez_compressed(os.path.join(W_, "asset_orbit.npz"), rgb=rgb, alpha=alpha)

    shadow = opt.get("shadow", "none")
    if shadow != "none":
        assert on_ground(opt)
        base_h = float(np.percentile(mu_rc[keep] @ n_up, 0.5)) if opt.get("feet_at_input_depth") else -hcam
        if shadow == "contact":
            Fs, Cs, Os = contact_splats(mu_rc, n_up, base_h)
            sh = {"contact": render_alpha(Fs, Cs, Os, V, colour=True, mode="antialiased")}
        else:                                          # "soft": the soft and the tight contact shadow, blended in the guide
            (m1, c1, o1), (m2, c2, o2) = soft_shadows(mu_rc, cov_rc, opa, n_up, base_h, obj_h)
            sh = {"soft": render_alpha(m1, c1, o1, V, colour=False, mode="classic"),
                  "contact": render_alpha(m2, c2, o2, V, colour=False, mode="classic") if len(m2) else np.zeros((len(V), C.H, C.W), np.uint8)}
        np.savez_compressed(os.path.join(W_, "shadow_orbit.npz"), **sh)

    json.dump({"object": obj, "up": n_up.tolist(), "camera_height_m": hcam, "ground_fit": fit, **info,
               "scale_about_camera": s, "centre": P.tolist(), "circle_centre": centre.tolist(), "circle_up": up_files.tolist(),
               "object_height_m": obj_h, "on_ground": on_ground(opt)}, open(os.path.join(W_, "level.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--object", required=True)
    ap.add_argument("--assets", required=True, help="the guidance assets folder")
    ap.add_argument("--work", required=True)
    ap.add_argument("--orbit_file", required=True, help="the benchmark's RealCam-I2V camera file (81 poses, 360/81 degrees apart)")
    ap.add_argument("--videos", default=None)
    a = ap.parse_args()
    v = C.load_videos(a.videos)
    place(a.object, C.object_options(v, a.object), a.assets, a.work, a.orbit_file)


if __name__ == "__main__":
    main()
