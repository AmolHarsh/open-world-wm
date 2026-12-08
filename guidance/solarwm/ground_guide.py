"""Stage 4, ground variants (GPU): the guide video with the 3D asset standing on the ground SolarWM draws.

Used instead of render_asset.py + scene_guide.py by the `measured_ground` and `own_scene` recipes. Pi3X
(measure_scene.py) gives the camera of every frame of SolarWM's scene video and the 3D points it shows.

  1. The lens is fitted to Pi3X's frame-0 points. The placed 3D asset goes into camera 0 by the same
     similarity as render_asset.py, then is scaled about camera 0 so that its frame-0 depth matches Pi3X's
     depth of the object in the input image (its frame-0 picture is unchanged).
  2. The ground is a RANSAC plane through Pi3X's frame-0 points in a ring round the base of the object in the
     input image. The asset is turned upright on it, then its lowest points are brought to the support height:
     --fit shift moves it along the plane's normal, --fit top scales it about its top point, --fit floor
     scales it about camera 0 (frame-0 picture unchanged) and puts it on the ground itself. The support height
     is that of the lowest points of the object in the input image (--support object_base) or the ground
     (--support ground, and always with --fit floor).
  3. Cameras: --cameras measured renders with Pi3X's cameras of the scene video; --cameras planned turns
     camera 0 by the rotations of SolarWM's camera trajectory about the asset's centre at camera-0 height.
  4. Erase (`measured_ground` only; the own scene has no object of SolarWM's): SolarWM's own drawing of the
     object is erased in every frame after the first: its TRACER masks (kept only near the asset in 3D with
     --erase-near-object), widened by 31 pixels, plus with --erase-box a box round the object of the input
     image projected with the measured cameras; Pi3X points at or below the support height (+3 cm) are kept.
     LaMa fills the erased pixels.
  5. A light contact shadow darkens the ground under the asset, and the asset is rendered on top. With
     measured cameras the shadow falls only where the scene shows the support plane (or erased pixels), and
     nearer scene points hide the asset (--occlude). Frame 0 stays the scene video's first frame.

Inputs: the scene video and its Pi3X file, the SolarWM sample's intrinsics and camera trajectory (camera.npz),
asset.ply, placement.json, the own-object masks of the unguided video (frame 0 locates the object of the input
image), big-lama.pt. Output: guide.npz (comp, obj, clear) as scene_guide.py writes it.

    python -m guidance.solarwm.ground_guide --scene unguided.mp4 --pi3x WORK/pi3x.npz --intrinsics WORK/intrinsics.npy \
        --camera WORK/camera.npz --asset assets/OBJECT/asset.ply --placement solarwm/OBJECT/placement.json \
        --masks WORK/own_object_masks.npz --lama big-lama.pt --out WORK/guide.npz [options from videos.json]
"""
import argparse
import json

import numpy as np

from guidance.solarwm import gaussians as gs
from guidance.common.lama import Lama
from guidance.common.video import read_video

W, H = gs.SOLAR_W, gs.SOLAR_H
RANSAC_SEED = 0
RANSAC_ITERS = 500
RANSAC_POINTS = 20000


def upsample(a):
    import cv2
    return cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def pi3x_lens(L0, CF0):
    """Pinhole lens (fx, fy, cx, cy) at 864 x 480 fitted to Pi3X's frame-0 points (u = fx X/Z + cx), confident pixels."""
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    good = (CF0 > np.percentile(CF0, 30)) & (L0[..., 2] > 1e-3)
    xz, yz = (L0[..., 0] / L0[..., 2])[good], (L0[..., 1] / L0[..., 2])[good]
    fx, cx = np.linalg.lstsq(np.stack([xz, np.ones_like(xz)], 1), uu[good], rcond=None)[0]
    fy, cy = np.linalg.lstsq(np.stack([yz, np.ones_like(yz)], 1), vv[good], rcond=None)[0]
    return (float(fx), float(fy), float(cx), float(cy)), good, uu, vv


def base_region(mask0, boxes_960):
    """Frame-0 own-object mask plus pedestal boxes given in input-image pixels (960 x 540 -> 864 x 480)."""
    ob = mask0.copy()
    for x0, y0, x1, y1 in boxes_960:
        ob[max(0, int((y0 - 10 / 3) * 0.9)):int((y1 - 10 / 3) * 0.9) + 1, max(0, int(x0 * 0.9)):int(x1 * 0.9) + 1] = True
    return ob


def ground_plane(L0, ob, good, vv, rng, ring_px=61):
    """RANSAC plane n.x + d = 0 (camera-0 axes, n pointing up out of the ground) through a ring round the object's base."""
    import cv2
    ys, xs = np.nonzero(ob)
    vt, vb = ys.min(), ys.max()
    ring = (cv2.dilate(ob.astype(np.uint8), np.ones((ring_px, ring_px), np.uint8)) > 0) & ~(cv2.dilate(ob.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    ring &= (vv >= vb - 0.15 * (vb - vt)) & good
    P = L0[ring]
    P = P[rng.permutation(len(P))[:RANSAC_POINTS]]
    tau = 0.01 * float(np.median(P[:, 2]))
    best = (0, None)
    for _ in range(RANSAC_ITERS):
        q = P[rng.choice(len(P), 3, replace=False)]
        n_ = np.cross(q[1] - q[0], q[2] - q[0])
        nn = np.linalg.norm(n_)
        if nn < 1e-9:
            continue
        n_ /= nn
        d_ = -n_ @ q[0]
        inl = np.abs(P @ n_ + d_) < tau
        if inl.sum() > best[0]:
            best = (int(inl.sum()), inl)
    Q = P[best[1]]
    cq = Q.mean(0)
    _, _, Vt = np.linalg.svd(Q - cq)
    n = Vt[2]
    d = -n @ cq
    if d < 0:
        n, d = -n, -d
    fit = best[0] / len(P)
    ang_up = float(np.degrees(np.arccos(np.clip(n @ np.array([0, -1.0, 0]), -1, 1))))
    assert fit >= 0.4 and ang_up <= 60, f"no usable ground: fit {fit:.2f}, normal {ang_up:.1f} deg from camera up"
    return n, d, fit, ang_up


def stand_on_ground(mu_p, cov_p, up_m, sel, n, d, h_sup, fit):
    """Upright on the plane, then the lowest points (0.5th percentile of height) to the support height."""
    cen = mu_p[sel].mean(0)
    upa = float(np.degrees(np.arccos(np.clip(up_m @ n, -1, 1))))
    if upa > 0.5:
        Ru = gs.rotation_between(up_m, n)
        mu_p = cen + (mu_p - cen) @ Ru.T
        cov_p = np.einsum("ij,njk,lk->nil", Ru, cov_p, Ru)
    hgt = mu_p @ n + d
    h_low = float(np.percentile(hgt[sel], 0.5))
    h_top = float(np.percentile(hgt[sel], 99.5))
    if fit == "floor":                     # scale about camera 0 until the lowest points touch the plane: n.(f p) + d = 0
        plow = mu_p[sel][np.argsort(hgt[sel])[max(0, int(0.005 * sel.sum()))]]
        f_ = float(-d / (n @ plow))
        mu_p = f_ * mu_p
        cov_p = (f_ ** 2) * cov_p
    elif fit == "top":
        f_ = (h_top - h_sup) / max(h_top - h_low, 1e-6)
        topp = mu_p[sel][np.argmax(hgt[sel])]
        topc = cen + ((topp - cen) @ n) * n
        mu_p = topc + f_ * (mu_p - topc)
        cov_p = (f_ ** 2) * cov_p
    else:
        f_ = 1.0
        mu_p = mu_p - (h_low - h_sup) * n
    hgt = mu_p @ n + d
    h_low2 = float(np.percentile(hgt[sel], 0.5))
    mu_p = mu_p - (h_low2 - h_sup) * n
    Hobj = float(np.percentile(hgt[sel], 99.5) - h_low2)
    return mu_p, cov_p, f_, Hobj


def planned_cameras(trajectory_c2w, mu_p, sel):
    """Camera 0 turned by the rotations of SolarWM's camera trajectory about the asset's centre at camera-0 height."""
    cc = np.linalg.inv(trajectory_c2w[0]) @ trajectory_c2w
    cen0 = mu_p[sel].mean(0)
    pivot = np.array([cen0[0], 0.0, cen0[2]])
    c2w = np.repeat(np.eye(4)[None], len(cc), 0)
    for t in range(len(cc)):
        c2w[t, :3, :3] = cc[t, :3, :3]
        c2w[t, :3, 3] = pivot - cc[t, :3, :3] @ pivot
    return c2w, pivot


def in_view_share(P, w2c, lens):
    """Share of the points inside the picture in each frame."""
    fx, fy, cx, cy = lens
    share = []
    for t in range(len(w2c)):
        pc = P @ w2c[t][:3, :3].T + w2c[t][:3, 3]
        z = pc[:, 2]
        u = fx * pc[:, 0] / np.maximum(z, 1e-6) + cx
        v = fy * pc[:, 1] / np.maximum(z, 1e-6) + cy
        share.append(float(((z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)).mean()))
    return np.array(share)


def contact_shadow(fo, opa_sel, hf, e1, e2, Hobj, soft, contact):
    """Darkening map on a ground grid under the object: contact term (points within 5% of the height) + soft term."""
    import cv2
    q2 = np.stack([fo @ e1, fo @ e2], 1)
    size = float(np.ptp(q2[hf < 0.5 * Hobj], 0).max())
    res = size / 200.0
    glo = q2.min(0) - 0.8 * size
    ghi = q2.max(0) + 0.8 * size
    gw, gh = int((ghi[0] - glo[0]) / res) + 2, int((ghi[1] - glo[1]) / res) + 2

    def splat(w_):
        g_ = np.zeros((gh, gw), np.float64)
        np.add.at(g_, (((q2[:, 1] - glo[1]) / res).astype(int), ((q2[:, 0] - glo[0]) / res).astype(int)), w_)
        return g_

    def nrm(g_):
        v = np.percentile(g_[g_ > g_.max() * 1e-3], 99) if g_.max() > 0 else 1.0
        return np.clip(g_ / max(v, 1e-12), 0, 1)
    con = cv2.GaussianBlur(splat(opa_sel * (hf < 0.05 * Hobj)), (0, 0), 0.03 * size / res)
    amb = cv2.GaussianBlur(splat(opa_sel * np.exp(-hf / (0.25 * Hobj))), (0, 0), 0.10 * size / res)
    dark = (1 - np.clip(contact * nrm(con) + soft * nrm(amb), 0, 0.9)).astype(np.float32)
    return dark, glo, res


def ground_guide(scene, px, intrinsics, trajectory_c2w, asset, masks, lama, own_scene=False, fit="top", support="object_base",
                 cameras="measured", erase_near_object=True, erase_box=False, shadow=(0.18, 0.20), occlude=True, pedestal_boxes=(),
                 device="cuda"):
    """trajectory_c2w: SolarWM's camera trajectory of the sample (camera.npz); it sets the depth of the similarity and,
    with cameras="planned", the rotations of the render."""
    import cv2
    rng = np.random.default_rng(RANSAC_SEED)
    plain = np.stack(read_video(scene))
    NF = len(plain)
    assert plain.shape[1:3] == (H, W), plain.shape
    c2w = px["c2w"].astype(np.float64)
    assert len(c2w) == NF, (len(c2w), NF)
    L0 = np.stack([upsample(px["lp0"][..., i]) for i in range(3)], -1)
    CF0 = upsample(px["conf0"])
    lens, good, uu, vv = pi3x_lens(L0, CF0)
    fx, fy, cx, cy = lens
    info = {"lens_solarwm": [round(float(x), 1) for x in gs.solarwm_lens(intrinsics)], "lens_pi3x": [round(x, 1) for x in lens]}
    # 1) into camera 0 for this lens, then scaled about camera 0 to Pi3X's depth of the photo object
    mu_m, cov_m, _, up_m, _ = gs.into_camera0(asset, lens, gs.orbit_centre_depth(trajectory_c2w))
    opa, col = asset["opacity"], asset["colour"]
    assert masks.shape == (NF, H, W), masks.shape
    _, a0, z0 = gs.render(mu_m, cov_m, opa, col, [np.eye(4)], lens, depth=True, device=device)
    a0, z0 = a0[0], z0[0]
    reg = (a0 > 0.5) & (cv2.erode(masks[0].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & good
    if reg.sum() < 200:
        reg = (a0 > 0.5) & good
    s = float(np.median(L0[..., 2][reg] / np.maximum(z0[reg], 1e-6)))
    mu_p, cov_p = s * mu_m, (s ** 2) * cov_m
    # 2) ground plane, upright, lowest points to the support height
    ob = base_region(masks[0], pedestal_boxes)
    n, d, floor_fit, ang_up = ground_plane(L0, ob, good, vv, rng)
    sel = opa > 0.5
    Pph = L0[(cv2.erode(masks[0].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & good]
    h_sup = max(0.0, float(np.percentile(Pph @ n + d, 0.5)))
    if fit == "floor" or support == "ground":
        h_sup = 0.0
    mu_p, cov_p, f_, Hobj = stand_on_ground(mu_p, cov_p, up_m, sel, n, d, h_sup, fit)
    info.update(depth_scale=s, floor_fit=round(floor_fit, 3), floor_normal_cam0=[round(float(x), 4) for x in n],
                camera0_height=round(float(d), 3), support_height=round(h_sup, 4), fit_scale=round(f_, 4), object_height=round(Hobj, 4))
    # 3) cameras, then world axes (camera 0 of the cameras used)
    measured = cameras == "measured"
    if not measured:
        assert len(trajectory_c2w) == NF, (len(trajectory_c2w), NF)
        c2w, pivot = planned_cameras(trajectory_c2w, mu_p, sel)
        info["pivot_cam0"] = [round(float(x), 4) for x in pivot]
    R0, t0 = c2w[0][:3, :3], c2w[0][:3, 3]
    mu_w, cov_w = gs.to_world(mu_p, cov_p, c2w[0])
    nw = R0 @ n
    dw = d - nw @ t0
    w2c = np.linalg.inv(c2w)
    camp = c2w[:, :3, 3]
    cw = mu_w[sel].mean(0)
    if own_scene:      # the asset stays where the input image shows it only while it is at least half in the picture in every frame
        fo_s = mu_w[sel]
        fo_s = fo_s[rng.permutation(len(fo_s))[:20000]]
        share = in_view_share(fo_s, w2c, lens)
        assert share.min() >= 0.5, f"the asset leaves the picture (in-view share {share.min():.2f})"
    e1 = R0[:, 0] - (R0[:, 0] @ nw) * nw
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(nw, e1)
    if e2 @ (cw - camp[0]) < 0:
        e2 = -e2
    # 4) erase box round the object of the input image (used with erase_box)
    Pob_w = L0[(cv2.erode(ob.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & good] @ R0.T + t0
    a1, a2, hh = Pob_w @ e1, Pob_w @ e2, Pob_w @ nw + dw
    lo1, hi1 = np.percentile(a1, [1, 99])
    lo2, hi2 = np.percentile(a2, [1, 99])
    w1 = hi1 - lo1
    hi2 = max(hi2, lo2 + w1)
    m1, m2 = 0.1 * w1, 0.1 * (hi2 - lo2)
    lo1, hi1, lo2, hi2 = lo1 - m1, hi1 + m1, lo2 - m2, hi2 + m2
    htop = 1.08 * float(np.percentile(hh, 99.5))
    corners = np.array([o + x * e1 + y * e2 + z * nw for x in (lo1, hi1) for y in (lo2, hi2) for z in (-0.05 * htop, htop) for o in [-dw * nw]])

    def box_mask(t):
        pc = corners @ w2c[t][:3, :3].T + w2c[t][:3, 3]
        if (pc[:, 2] < 0.05).any():
            return None
        uv = np.stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy], 1).astype(np.int32)
        m = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(uv), 1)
        return cv2.dilate(m, np.ones((15, 15), np.uint8)) > 0
    # 5) the asset along the cameras, the contact shadow, the erase and the composite
    RGB, ALP, ZOB = gs.render(mu_w, cov_w, opa, col, w2c, lens, depth=True, device=device)
    hr = mu_w[sel] - cw
    hr = hr - np.outer(hr @ nw, nw)
    RAD = 1.4 * float(np.percentile(np.linalg.norm(hr, axis=1), 99)) + 0.05
    HTOP = float((mu_w[sel] @ nw + dw).max()) + 0.15
    fo = mu_w[sel]
    hf = fo @ nw + dw - h_sup
    DARK, glo, res = contact_shadow(fo, opa[sel], hf, e1, e2, Hobj, *shadow)
    rc = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], -1).reshape(-1, 3)
    lph = px["lp_half"].astype(np.float32)
    comp, objm = [plain[0]], [np.zeros((H, W), bool)]
    for t in range(1, NF):
        Rt, Ct = c2w[t][:3, :3], c2w[t][:3, 3]
        Lt = np.stack([cv2.resize(lph[t][..., i], (W, H), interpolation=cv2.INTER_NEAREST) for i in range(3)], -1)
        Pw_ = Lt @ Rt.T + Ct
        pmt = masks[t].copy() if not own_scene else np.zeros((H, W), bool)
        if erase_near_object and not own_scene:
            rr = Pw_ - cw
            hv = rr @ nw
            rh = np.linalg.norm(rr - hv[..., None] * nw, axis=-1)
            hh_ = hv + (cw @ nw + dw)
            pmt &= (rh < RAD) & (hh_ > h_sup - 0.03) & (hh_ < HTOP)
        m = cv2.dilate(pmt.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        if erase_box and not own_scene:
            bm = box_mask(t)
            if bm is not None:
                m |= bm
        keep = (Pw_ @ nw + dw) < h_sup + 0.03                                  # SolarWM's own support and ground stay
        m &= ~keep
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        bg = lama.fill(plain[t], m) if m.any() else plain[t]
        dwr = rc @ Rt.T
        den = dwr @ nw
        hit = den < -1e-9
        lam = np.where(hit, -(Ct @ nw + dw - h_sup) / np.where(hit, den, -1.0), 0.0)
        hit &= lam > 0
        zf = (lam * rc[:, 2]).reshape(H, W)                                    # camera-axis depth of the support plane
        zb = cv2.resize(lph[t][..., 2], (W, H), interpolation=cv2.INTER_LINEAR)  # Pi3X depth of what the scene frame shows
        Pf = Ct + lam[:, None] * dwr
        gx = np.where(hit, (Pf @ e1 - glo[0]) / res, -10.0).astype(np.float32).reshape(H, W)
        gy = np.where(hit, (Pf @ e2 - glo[1]) / res, -10.0).astype(np.float32).reshape(H, W)
        dk = cv2.remap(DARK, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
        if measured:                                                           # only on the support itself or the erased pixels
            dk = np.where(m | (np.abs(zf / np.maximum(zb, 1e-6) - 1) < 0.06), dk, 1.0)
        at = ALP[t].copy()
        if occlude and measured:
            occ = (~m) & (zb < 0.92 * ZOB[t]) & (at > 0.02)
            occ = cv2.dilate(occ.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            at[occ] = 0.0
        a_ = at[..., None]
        comp.append((a_ * RGB[t] + (1 - a_) * bg.astype(np.float32) * dk[..., None]).round().clip(0, 255).astype(np.uint8))
        objm.append(at > 0.5)
    comp, objm = np.stack(comp), np.stack(objm)
    clear = ~objm
    clear[0] = False
    return comp, objm, clear, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scene", required=True, help="SolarWM's scene video: the unguided video, or SolarWM's own scene (--own-scene)")
    ap.add_argument("--own-scene", type=int, default=0, help="1: the scene video has no object of SolarWM's (nothing is erased)")
    ap.add_argument("--pi3x", required=True, help="Pi3X file of the scene video (measure_scene.py)")
    ap.add_argument("--intrinsics", required=True, help="intrinsics.npy of the SolarWM sample")
    ap.add_argument("--camera", required=True, help="camera.npz of the SolarWM sample (its camera trajectory)")
    ap.add_argument("--asset", required=True)
    ap.add_argument("--placement", required=True)
    ap.add_argument("--masks", required=True, help="own-object masks of the unguided video (frame 0 locates the object of the input image)")
    ap.add_argument("--lama", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fit", choices=("top", "shift", "floor"), default="top")
    ap.add_argument("--support", choices=("object_base", "ground"), default="object_base")
    ap.add_argument("--cameras", choices=("measured", "planned"), default="measured")
    ap.add_argument("--erase-near-object", type=int, default=1)
    ap.add_argument("--erase-box", type=int, default=0)
    ap.add_argument("--shadow", default="0.18,0.20", help="soft,contact darkening")
    ap.add_argument("--occlude", type=int, default=1)
    ap.add_argument("--pedestal-boxes", default="[]", help="JSON list of [x0, y0, x1, y1] boxes in input-image pixels")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    asset = gs.load_asset(a.asset, a.placement)
    traj = np.load(a.camera)["c2w"].astype(np.float64)
    comp, obj, clear, info = ground_guide(a.scene, np.load(a.pi3x), np.load(a.intrinsics), traj, asset, np.load(a.masks)["mask"],
                                          Lama(a.lama, a.device), bool(a.own_scene), a.fit, a.support, a.cameras,
                                          bool(a.erase_near_object), bool(a.erase_box), tuple(float(x) for x in a.shadow.split(",")),
                                          bool(a.occlude), json.loads(a.pedestal_boxes), a.device)
    np.savez_compressed(a.out, comp=comp, obj=obj, clear=clear)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
