"""GEN3C step 1: settle the placed 3D asset in GEN3C's 3D cache and set the camera trajectory of the guided run.

Inputs (all in GEN3C's world = the input camera, OpenCV axes, 1280x704):
  --cache        GEN3C's 3D cache of the input image with the 3D asset placed where the input image shows the object
                 (slot 0 = the input image's points, slot 1 = the object's points, w2cs_all / Ks_all = the 121 cameras)
  --asset        the 3D asset (Gaussian PLY)
  --placement    placement.json: {"A": 3x3, "b": 3}, the similarity x -> A x + b that puts the asset into the cache
  --object_free_image   the input image with the object (and its shadow, pedestal or reflection where they belong to it)
                 erased; without it the object is erased from the input image with LaMa
  --input_object_mask   TRACER masks whose frame 0 is the input image's object (needed by --fit_outline and --erase_object_mask)
  --lama         big-lama TorchScript file (only used without --object_free_image, or with --clean_dark_specks)
Options (videos.json):
  --placement_mode on_ground | on_water | flying
      on_ground / on_water: the asset stands on the ground plane (a plane fitted to the input image's own points in a ring
      around the base of the object). With the level trajectory it is levelled and set on the plane, then turned, scaled
      and slid along the plane so that its outline in the input view matches the original outline (applied when it is off
      the plane by more than 4 % of its height or tilted by more than 4 deg). On GEN3C's own circle it is either slid along
      the input camera's rays onto the plane and levelled there, or levelled about its centre and set straight on the plane,
      whichever keeps the input-view outline closer (applied when it is off the plane by more than 4 % or tilted by more
      than 6 deg; levelling only above 6 deg). flying: the asset is not moved.
  --trajectory level | gen3c_circle
      level: a level circle about the ground normal through the object's centre, starting at the input camera, 3 deg per
      frame in the direction of GEN3C's own circle (the camera keeps its start height); gen3c_circle: GEN3C's own circle.
  --own_scene    also write the scene cache (GEN3C's own scene without the object); always on for --trajectory level
  --turn_180     turn the asset 180 deg about its up axis before everything else
  --level_flying level a flying asset (its up axis onto the ground normal) about its centre; the trajectory centre stays
  --fit_outline  after --turn_180: turn about the up axis (+-60 deg), scale (0.85-1.2) and shift the asset for the best
                 overlap with the input image's object outline (TRACER mask, quarter resolution)
  --rest length | length_and_width   rest the asset on its lowest supports along its long axis (and its short axis)
  --sink F       lower the asset by F x its height after resting
  --keep_tilt    do not level the asset (its up axis is not known)
  --erase_object_mask   add the TRACER object of the input image (dilated 25 px, holes filled) to the erased region
  --clean_dark_specks   erase dark specks left next to the erased region (LaMa)
  --no_ground_fill      in the scene cache, do not refill the erased region with the ground plane
Outputs (in --out):
  cache_guided.npz   the cache for the guided run: slot 0 without the original object, slot 1 moved with the asset, new cameras
  placement_guided.json   {"A", "b", "correction"}: the asset's final similarity in the cache (used by the guide)
  cache_scene.npz    (level trajectory or --own_scene) the cache for GEN3C's own scene without the object: start image =
                     the object-free image, slot 1 empty, the erased region refilled with the ground plane
  report.json        the measured plane, tilt, scales and outline overlaps
Command line:
  python -m guidance.gen3c.correct_placement --cache cache.npz --asset asset.ply --placement placement.json \
      --object_free_image object_free.png --placement_mode on_ground --trajectory level --out work/<video>
Runs on a CPU (LaMa runs on a GPU when one is visible).
"""
import argparse
import json
import os

import cv2
import numpy as np

from guidance.common.gaussians import read_ply
from guidance.gen3c.splat import centres, opacity


def rot_axis(ax, th):
    ax = ax / np.linalg.norm(ax)
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def lama_on_cpu_or_gpu(path, image, mask):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lama = torch.jit.load(path, map_location=dev).eval()
    H, W = mask.shape
    x = torch.from_numpy(image).to(dev).permute(2, 0, 1)[None].float() / 255
    mm = torch.from_numpy(mask.astype(np.float32)).to(dev)[None, None]
    with torch.no_grad():
        out = lama(x, mm)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255
    return np.where(mask[..., None], out[:H, :W], image).round().clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True); ap.add_argument("--asset", required=True); ap.add_argument("--placement", required=True)
    ap.add_argument("--object_free_image"); ap.add_argument("--input_object_mask"); ap.add_argument("--lama")
    ap.add_argument("--placement_mode", required=True, choices=["on_ground", "on_water", "flying"])
    ap.add_argument("--trajectory", required=True, choices=["level", "gen3c_circle"])
    ap.add_argument("--own_scene", action="store_true"); ap.add_argument("--turn_180", action="store_true")
    ap.add_argument("--level_flying", action="store_true"); ap.add_argument("--fit_outline", action="store_true")
    ap.add_argument("--rest", choices=["length", "length_and_width"]); ap.add_argument("--sink", type=float, default=0.0)
    ap.add_argument("--keep_tilt", action="store_true"); ap.add_argument("--erase_object_mask", action="store_true")
    ap.add_argument("--clean_dark_specks", action="store_true"); ap.add_argument("--no_ground_fill", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    MODE = {"on_ground": "ground", "on_water": "water", "flying": "fly"}[a.placement_mode]
    LEVEL_ORBIT = a.trajectory == "level"
    rng = np.random.default_rng(0)
    rep = dict(placement_mode=a.placement_mode, trajectory=a.trajectory)

    z = np.load(a.cache); Z = {k: z[k] for k in z.files}
    if "slot1_photo_points" in Z:
        raise SystemExit(f"{a.cache} has no input-image colours yet: run guidance.gen3c.photo_colours first (stage 0)")
    P0 = Z["points_key_frames"][0].astype(np.float64); M0 = Z["mask_key_frames"][0, 0] > 0.5; H, W = M0.shape
    P1 = Z["points_key_frames"][1].astype(np.float64); M1 = Z["mask_key_frames"][1, 0] > 0.5
    w2c = Z["w2cs_all"].astype(np.float64); Ks = Z["Ks_all"].astype(np.float64); K0 = Ks[0]; NF = len(w2c)
    assert np.allclose(w2c[0], np.eye(4), atol=1e-5), "GEN3C's world must be the input camera"
    ref = np.clip((Z["images_key_frames"][0].transpose(1, 2, 0) + 1) * 127.5, 0, 255).round().astype(np.uint8)
    pj = json.load(open(a.placement)); A, b = np.array(pj["A"], float), np.array(pj["b"], float)
    s0 = float(np.cbrt(abs(np.linalg.det(A)))); R0 = A / s0

    g = read_ply(a.asset); xyz = centres(g); opa = opacity(g)
    X = (xyz @ A.T + b)[opa > 0.3]; Xs = X[rng.choice(len(X), min(len(X), 25000), replace=False)]

    def sil_of(Y, K=K0, w2=np.eye(4), close=9):
        Yc = Y @ w2[:3, :3].T + w2[:3, 3]; uvw = Yc @ K.T; ok = uvw[:, 2] > 1e-6
        u = uvw[ok, 0] / uvw[ok, 2]; v = uvw[ok, 1] / uvw[ok, 2]
        k = (u >= 0) & (u < W) & (v >= 0) & (v < H); m = np.zeros((H, W), np.uint8); m[v[k].astype(int), u[k].astype(int)] = 1
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8)) > 0

    sil0 = sil_of(X); ys, xs = np.nonzero(sil0); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); bh = y1 - y0 + 1
    size = float(np.linalg.norm(np.percentile(X, 99, 0) - np.percentile(X, 1, 0)))

    # ---- ground plane: RANSAC on the input image's points in a ring around the lower part of the object
    ring = (cv2.dilate(sil0.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0) & ~(cv2.dilate(sil0.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0)
    ring[: int(y0 + 0.55 * bh)] = False; zo = X[:, 2]
    cand = ring & M0 & (P0[..., 2] > 0.4 * np.percentile(zo, 5)) & (P0[..., 2] < 2.5 * np.percentile(zo, 95))
    if cand.sum() < 300:   # nothing right around the base (flying objects): the broad band below the object
        band = np.zeros((H, W), bool); bw = x1 - x0 + 1
        band[max(0, int(y1 - 0.2 * bh)):min(H, int(y1 + 0.8 * bh) + 1), max(0, int(x0 - 0.7 * bw)):min(W, int(x1 + 0.7 * bw) + 1)] = True
        cand = band & M0 & ~(cv2.dilate(sil0.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0); rep["plane_from"] = "broad band"
    else:
        rep["plane_from"] = "ring at the base"
    G = P0[cand]; plane = None
    if len(G) >= 300:
        Gs = G[rng.choice(len(G), min(len(G), 40000), replace=False)]; thr = 0.012 * size; best = (0, None)
        for _ in range(3000):
            p = Gs[rng.choice(len(Gs), 3, replace=False)]; nn = np.cross(p[1] - p[0], p[2] - p[0]); ln = np.linalg.norm(nn)
            if ln < 1e-12:
                continue
            nn /= ln; dd = -nn @ p[0]; c = int((np.abs(Gs @ nn + dd) < thr).sum())
            if c > best[0]:
                best = (c, (nn, dd))
        nn, dd = best[1]; inl = np.abs(G @ nn + dd) < thr; Q = G[inl]; cq = Q.mean(0)
        nn = np.linalg.svd(Q - cq, full_matrices=False)[2][2]; dd = -nn @ cq
        if dd < 0:
            nn, dd = -nn, -dd
        plane = (nn, dd); rep.update(plane_normal=np.round(nn, 4).tolist(), camera_height=round(float(dd), 4), inlier_share=round(float(inl.mean()), 3))

    def cam_heights(w2s):
        C = np.array([-(m[:3, :3].T @ m[:3, 3]) for m in w2s]); return C @ plane[0] + plane[1]

    # ---- turns applied before the corrections (the input-view reference outline sil0 stays that of the cache placement)
    TPRE = np.eye(4); ORBIT_CEN = None
    if a.turn_180 or a.level_flying:
        assert plane is not None, "no plane"
        nn_, dd_ = plane; axes_ = np.concatenate([R0.T, -R0.T]); up_ = axes_[np.argmax(axes_ @ nn_)]; c_ = np.median(X, 0)
        if a.turn_180:
            Rf = rot_axis(up_, np.pi); Tf = np.eye(4); Tf[:3, :3] = Rf; Tf[:3, 3] = c_ - Rf @ c_; TPRE = Tf @ TPRE
        if a.level_flying:
            assert MODE == "fly", "--level_flying is for flying objects"
            tilt_ = float(np.degrees(np.arccos(np.clip(up_ @ nn_, -1, 1)))); ax_ = np.cross(up_, nn_)
            if np.linalg.norm(ax_) > 1e-9:
                Rl_ = rot_axis(ax_, np.radians(tilt_)); Tl = np.eye(4); Tl[:3, :3] = Rl_; Tl[:3, 3] = c_ - Rl_ @ c_; TPRE = Tl @ TPRE
            rep["level_flying_deg"] = round(tilt_, 1); ORBIT_CEN = c_; up_ = nn_ / np.linalg.norm(nn_)
        X = X @ TPRE[:3, :3].T + TPRE[:3, 3]; Xs = Xs @ TPRE[:3, :3].T + TPRE[:3, 3]; R0 = TPRE[:3, :3] @ R0
        if a.fit_outline:   # yaw / scale / shift for the best overlap with the input image's object outline (pitch kept)
            assert a.input_object_mask, "--fit_outline needs --input_object_mask"
            PG_, PF_ = np.array([0.0]), np.array([0.0])
            trm_ = cv2.resize(np.load(a.input_object_mask)["mask"][0].astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_NEAREST) > 0
            Kq_ = K0.copy(); Kq_[:2] *= 0.25; Xq_ = Xs[:20000]; ray_ = c_ / np.linalg.norm(c_); lat_ = np.cross(up_, ray_); lat_ /= np.linalg.norm(lat_)
            ex_, ey_ = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])

            def Tfit(yw, pt, sc, sx, sy):
                Rr = rot_axis(lat_, np.radians(pt)) @ rot_axis(up_, np.radians(yw)); Tt = np.eye(4)
                Tt[:3, :3] = sc * Rr; Tt[:3, 3] = c_ - sc * Rr @ c_ + (sx * ex_ + sy * ey_) * size; return Tt

            def iouq(Tt):
                Y_ = Xq_ @ Tt[:3, :3].T + Tt[:3, 3]; uvw = Y_ @ Kq_.T; ok = uvw[:, 2] > 1e-6
                u = (uvw[ok, 0] / uvw[ok, 2]).astype(int); v = (uvw[ok, 1] / uvw[ok, 2]).astype(int)
                k = (u >= 0) & (u < W // 4) & (v >= 0) & (v < H // 4); m = np.zeros((H // 4, W // 4), np.uint8); m[v[k], u[k]] = 1
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
                return float((m & trm_).sum() / max((m | trm_).sum(), 1))

            best_ = (iouq(np.eye(4)), (0.0, 0.0, 1.0, 0.0, 0.0)); start_iou = best_[0]
            for yw in np.arange(-60, 61, 6.0):
                for pt in PG_:
                    for sc in (0.85, 1.0, 1.15):
                        for sx in (-0.1, 0.0, 0.1):
                            for sy in (-0.1, 0.0, 0.1):
                                v_ = iouq(Tfit(yw, pt, sc, sx, sy))
                                if v_ > best_[0] + 1e-9:
                                    best_ = (v_, (yw, pt, sc, sx, sy))
            for _ in range(2):
                yw0, pt0, sc0, sx0, sy0 = best_[1]
                for yw in yw0 + np.arange(-4, 5, 1.0):
                    for pt in pt0 + PF_:
                        v_ = iouq(Tfit(yw, pt, sc0, sx0, sy0)); best_ = (v_, (yw, pt, sc0, sx0, sy0)) if v_ > best_[0] + 1e-9 else best_
                yw0, pt0, sc0, sx0, sy0 = best_[1]
                for sc in sc0 + np.arange(-5, 6) * 0.01:
                    for sx in sx0 + np.arange(-4, 5) * 0.01:
                        for sy in sy0 + np.arange(-4, 5) * 0.01:
                            v_ = iouq(Tfit(yw0, pt0, sc, sx, sy)); best_ = (v_, (yw0, pt0, sc, sx, sy)) if v_ > best_[0] + 1e-9 else best_
            Tb_ = Tfit(*best_[1]); TPRE = Tb_ @ TPRE; X = X @ Tb_[:3, :3].T + Tb_[:3, 3]; Xs = Xs @ Tb_[:3, :3].T + Tb_[:3, 3]; R0 = Tb_[:3, :3] @ R0
            rep["fit_outline"] = dict(yaw_deg=best_[1][0], scale=round(best_[1][2], 3), shift_share=[round(best_[1][3], 3), round(best_[1][4], 3)],
                                      iou_before=round(start_iou, 3), iou_after=round(best_[0], 3))

    # ---- placement correction
    T = np.eye(4)
    if MODE in ("ground", "water"):
        assert plane is not None, "no ground plane"
        nn, dd = plane; h = X @ nn + dd; bot = float(np.percentile(h, 0.3)); objh = float(np.percentile(h, 99.7) - bot)
        axes = np.concatenate([R0.T, -R0.T]); cand_up = axes[np.argmax(axes @ nn)]; tilt = float(np.degrees(np.arccos(np.clip(cand_up @ nn, -1, 1))))
        rep.update(object_height=round(objh, 4), bottom_gap_share=round(bot / objh, 3), tilt_deg=round(tilt, 1))
        LEVEL_OK = not a.keep_tilt
        GAP_FIX = abs(bot) > 0.04 * objh; LEVEL = tilt > 6.0 and LEVEL_OK
        if not LEVEL_ORBIT and (GAP_FIX or LEVEL):
            # GEN3C's own circle: (a) close the gap along the input camera's rays, then level about the contact point and set on the
            # plane, or (b) level about the centre and set straight on the plane; the one whose input-view outline is closer
            def rot_about(c, th):
                ax = np.cross(cand_up, nn); ax /= np.linalg.norm(ax); Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                Rl = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx; Tt = np.eye(4); Tt[:3, :3] = Rl; Tt[:3, 3] = c - Rl @ c; return Tt

            def onto(Tt):
                Y = X @ Tt[:3, :3].T + Tt[:3, 3]; hb = float(np.percentile(Y @ nn + dd, 0.3)); T2 = np.eye(4); T2[:3, 3] = -hb * nn; return T2 @ Tt

            def ov(Tt):
                sn = sil_of(X @ Tt[:3, :3].T + Tt[:3, 3]); return float((sn & sil0).sum() / max((sn | sil0).sum(), 1))

            Ta = np.eye(4)
            if GAP_FIX:
                ub = float(np.percentile(X @ nn, 0.3)); lam = dd / -ub if ub < 0 else 1.0; Ta = np.diag([lam, lam, lam, 1.0])
            if LEVEL:
                Y = X @ Ta[:3, :3].T + Ta[:3, 3]; Ta = onto(rot_about(Y.mean(0) - ((Y.mean(0) @ nn + dd) * nn), np.radians(tilt)) @ Ta)
            Tb = onto(rot_about(np.median(X, 0), np.radians(tilt)) if LEVEL else np.eye(4))
            ia, ib = ov(Ta), ov(Tb); T = Ta if ia >= ib else Tb
            rep.update(corrected=("along the camera rays" if ia >= ib else "straight onto the plane"), levelled=bool(LEVEL), outline_iou=round(max(ia, ib), 3))
        elif not LEVEL_ORBIT:
            rep["corrected"] = False
        elif abs(bot) > 0.04 * objh or tilt > 4.0:
            # (1) slide along the input camera's rays until the lowest point touches the plane (input view unchanged)
            ub = float(np.percentile(X @ nn, 0.3)); lam = dd / -ub if ub < 0 else 1.0; T0 = np.diag([lam, lam, lam, 1.0])
            # (2) level about the contact point under the centre; (3) back onto the plane
            Y = X @ T0[:3, :3].T; c = Y.mean(0) - ((Y.mean(0) @ nn + dd) * nn); ax = np.cross(cand_up, nn); sa = np.linalg.norm(ax)
            if sa > 1e-9 and tilt > 0.5 and LEVEL_OK:
                ax /= sa; th = np.radians(tilt); Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                Rl = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
            else:
                Rl = np.eye(3)
            T1 = np.eye(4); T1[:3, :3] = Rl; T1[:3, 3] = c - Rl @ c; T01 = T1 @ T0
            Y = X @ T01[:3, :3].T + T01[:3, 3]; hb = float(np.percentile(Y @ nn + dd, 0.3)); T2 = np.eye(4); T2[:3, 3] = -hb * nn; T12 = T2 @ T01
            # (4) turn about the vertical, scale about the contact point and slide along the plane for the best input-view outline
            e1 = np.cross(nn, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(nn, e1)
            Ys = Xs @ T12[:3, :3].T + T12[:3, 3]; foot = Ys.mean(0) - ((Ys.mean(0) @ nn + dd) * nn)
            Kq = K0.copy(); Kq[:2] *= 0.25; hq, wq = H // 4, W // 4

            def silq(Y_):
                uvw = Y_ @ Kq.T; ok = uvw[:, 2] > 1e-6; u = uvw[ok, 0] / uvw[ok, 2]; v = uvw[ok, 1] / uvw[ok, 2]; k = (u >= 0) & (u < wq) & (v >= 0) & (v < hq)
                m = np.zeros((hq, wq), np.uint8); m[v[k].astype(int), u[k].astype(int)] = 1
                return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0

            Xq = Xs[:15000]; s_old = silq(Xq)
            Kn = np.array([[0, -nn[2], nn[1]], [nn[2], 0, -nn[0]], [-nn[1], nn[0], 0]])

            def place(hd, sc, a_, bb):
                th = np.radians(hd); Rh = np.eye(3) + np.sin(th) * Kn + (1 - np.cos(th)) * Kn @ Kn
                Tt = np.eye(4); Tt[:3, :3] = sc * Rh; Tt[:3, 3] = foot - sc * Rh @ foot + a_ * e1 + bb * e2; return Tt

            def iou(Tt):
                m = silq(Xq @ Tt[:3, :3].T + Tt[:3, 3]); return (m & s_old).sum() / max((m | s_old).sum(), 1)

            def search(hds, scs, ass, bbs, best):
                for hd in hds:
                    for sc in scs:
                        for a_ in ass:
                            for bb in bbs:
                                v_ = iou(place(hd, sc, a_, bb) @ T12)
                                if v_ > best[0] + 1e-9:
                                    best = (v_, (hd, sc, a_, bb))
                return best

            best = (iou(T12), (0.0, 1.0, 0.0, 0.0))
            best = search(np.arange(-12, 13, 4.0), np.arange(0.8, 1.451, 0.05), np.arange(-10, 11) * 0.04 * size, np.arange(-10, 11) * 0.04 * size, best)
            h0, s0_, a0, b0 = best[1]
            best = search(h0 + np.arange(-4, 5, 1.0), s0_ + np.arange(-5, 6) * 0.01, a0 + np.arange(-5, 6) * 0.008 * size, b0 + np.arange(-5, 6) * 0.008 * size, best)
            hd, sc, a_, bb = best[1]; T = place(hd, sc, a_, bb) @ T12
            rep.update(corrected=True, along_rays_scale=round(float(lam), 3), turn_deg=round(float(hd), 1), slide_scale=round(float(sc), 3),
                       outline_iou=round(float(best[0]), 3))
        else:
            rep["corrected"] = False
    else:
        rep["corrected"] = False
    Xn = X @ T[:3, :3].T + T[:3, 3]

    # ---- rest on the lowest supports (side view along the long horizontal axis; then the front view for length_and_width)
    if a.rest and MODE in ("ground", "water"):
        nn, dd = plane; e1_ = np.cross(nn, [1.0, 0, 0]); e1_ /= np.linalg.norm(e1_); e2_ = np.cross(nn, e1_)
        uv_ = np.stack([Xn @ e1_, Xn @ e2_], 1); w_, V_ = np.linalg.eigh(np.cov((uv_ - uv_.mean(0)).T)); rest_deg = []
        for ax2 in ([V_[:, 1]] if a.rest == "length" else [V_[:, 1], V_[:, 0]]):
            Y = X @ T[:3, :3].T + T[:3, 3]; al = ax2[0] * e1_ + ax2[1] * e2_; s_ = (Y - Y.mean(0)) @ al; h_ = Y @ nn + dd
            ed = np.linspace(s_.min(), s_.max(), 161); bi = np.clip(np.digitize(s_, ed) - 1, 0, 159); pts = []
            for j in range(160):
                m_ = bi == j
                if m_.sum() >= 30:
                    k_ = np.where(m_)[0]; hj = np.percentile(h_[k_], 2); pts.append((float(np.median(s_[k_][h_[k_] <= hj])), float(hj)))
            hull = []
            for p_ in pts:   # lower convex hull (monotone chain)
                while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p_[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p_[0] - hull[-2][0]) <= 0:
                    hull.pop()
                hull.append(p_)
            j_ = next(i for i in range(len(hull) - 1) if hull[i][0] <= 0.0 <= hull[i + 1][0])   # the hull edge under the centre
            (sa, ha), (sb, hb_) = hull[j_], hull[j_ + 1]; phi = -np.arctan2(hb_ - ha, sb - sa); piv = Y.mean(0) + sa * al + (ha - (Y.mean(0) @ nn + dd)) * nn
            k3 = np.cross(al, nn); k3 /= np.linalg.norm(k3); Kx = np.array([[0, -k3[2], k3[1]], [k3[2], 0, -k3[0]], [-k3[1], k3[0], 0]])
            Rr = np.eye(3) + np.sin(phi) * Kx + (1 - np.cos(phi)) * Kx @ Kx; Tr = np.eye(4); Tr[:3, :3] = Rr; Tr[:3, 3] = piv - Rr @ piv
            T = Tr @ T; Y = X @ T[:3, :3].T + T[:3, 3]; T2 = np.eye(4); T2[:3, 3] = -float(np.percentile(Y @ nn + dd, 0.3)) * nn; T = T2 @ T
            rest_deg.append(round(float(np.degrees(phi)), 2))
        Xn = X @ T[:3, :3].T + T[:3, 3]; rep.update(rest=a.rest, rest_turn_deg=rest_deg)
    if a.sink > 0 and MODE in ("ground", "water"):
        nn, dd = plane; Xn = X @ T[:3, :3].T + T[:3, 3]; oh_ = float(np.ptp(Xn @ nn)); T2 = np.eye(4); T2[:3, 3] = -a.sink * oh_ * nn; T = T2 @ T
        Xn = X @ T[:3, :3].T + T[:3, 3]; rep["sink_share"] = a.sink

    # ---- camera trajectory
    w2n = w2c.copy()
    if LEVEL_ORBIT:
        assert plane is not None, "no plane for a level trajectory"
        nn, dd = plane; cen = np.median(Xn, 0) if ORBIT_CEN is None else ORBIT_CEN
        C = np.array([-(m[:3, :3].T @ m[:3, 3]) for m in w2c]); rel = C - cen; rel -= np.outer(rel @ nn, nn)
        e1 = rel[0] / np.linalg.norm(rel[0]); e2 = np.cross(nn, e1); ang = np.unwrap(np.arctan2(rel @ e2, rel @ e1)); step = float(np.median(np.diff(ang)))
        sign = 1.0 if step > 0 else -1.0; dth = sign * np.radians(360.0 / (NF - 1))
        for k in range(NF):
            th = dth * k; Kx = np.array([[0, -nn[2], nn[1]], [nn[2], 0, -nn[0]], [-nn[1], nn[0], 0]]); Rk = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
            M = np.eye(4); M[:3, :3] = Rk; M[:3, 3] = cen - Rk @ cen   # rotation of the world about the vertical axis through the object
            w2n[k] = np.linalg.inv(M)                                   # camera k = the input camera carried round by M
        rep.update(gen3c_step_deg=round(float(np.degrees(step)), 3), lowest_camera_height_share=round(float(cam_heights(w2n).min() / cam_heights(w2n)[0]), 3))

    # ---- the original object's region in the input image: where the object-free image differs, plus the cache's cut-out
    hole = (~M0) & (cv2.dilate(sil0.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)
    if a.object_free_image:
        no = cv2.resize(cv2.cvtColor(cv2.imread(a.object_free_image), cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_CUBIC)
        dif = cv2.GaussianBlur(np.abs(no.astype(np.float32) - ref.astype(np.float32)).mean(-1), (5, 5), 0) > 10
        dif = cv2.morphologyEx(cv2.morphologyEx(dif.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(dif, 8); keep = np.zeros_like(dif)
        for i in range(1, n_):
            if st_[i, cv2.CC_STAT_AREA] >= 200:
                keep[lab_ == i] = 1
        Rm = (cv2.dilate(keep, np.ones((7, 7), np.uint8)) > 0) | hole
        erased = np.where(Rm[..., None], no, ref).astype(np.uint8)
    else:
        assert a.lama, "without --object_free_image the object is erased with LaMa: give --lama"
        Rm = cv2.dilate(hole.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        if a.erase_object_mask:
            tr_ = cv2.resize(np.load(a.input_object_mask)["mask"][0].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            Rm = Rm | (cv2.dilate(tr_, np.ones((25, 25), np.uint8)) > 0); cs_, _ = cv2.findContours(Rm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            Rf_ = np.zeros((H, W), np.uint8); cv2.drawContours(Rf_, cs_, -1, 1, -1); Rm = Rf_ > 0
        erased = lama_on_cpu_or_gpu(a.lama, ref, Rm)
    if a.clean_dark_specks:   # dark specks next to the erased region (left-over parts of the object), filled with LaMa
        gy = cv2.cvtColor(erased, cv2.COLOR_RGB2GRAY); bgm = cv2.medianBlur(gy, 51).astype(np.float32)
        dk = ((gy.astype(np.float32) < 0.6 * bgm) & (cv2.dilate(Rm.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)).astype(np.uint8)
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(dk, 8); dk2 = np.zeros_like(dk)
        for i in range(1, n_):
            if st_[i, cv2.CC_STAT_AREA] >= 20:
                dk2[lab_ == i] = 1
        dk2 = cv2.dilate(dk2, np.ones((15, 15), np.uint8)) > 0
        erased = lama_on_cpu_or_gpu(a.lama, erased, dk2); Rm = Rm | dk2
    rep["erased_share"] = round(float(Rm.mean()), 4)

    # ---- the cache of the guided run and the final placement of the asset
    TALL = T @ TPRE; P1n = P1.copy(); P1n[M1] = P1[M1] @ TALL[:3, :3].T + TALL[:3, 3]
    Zf = dict(Z); Zf["points_key_frames"] = Z["points_key_frames"].copy(); Zf["points_key_frames"][1] = P1n.astype(Z["points_key_frames"].dtype)
    mkf = Z["mask_key_frames"].copy(); mkf[0, 0] = (M0 & ~Rm).astype(mkf.dtype); Zf["mask_key_frames"] = mkf
    Zf["w2cs_all"] = w2n.astype(Z["w2cs_all"].dtype); np.savez(os.path.join(a.out, "cache_guided.npz"), **Zf)
    An, bn = TALL[:3, :3] @ A, TALL[:3, :3] @ b + TALL[:3, 3]
    json.dump(dict(A=An.tolist(), b=bn.tolist(), correction=TALL.tolist()), open(os.path.join(a.out, "placement_guided.json"), "w"), indent=1)

    # ---- the cache of GEN3C's own scene without the object: start image = the object-free image; in the erased region only the
    # ground is refilled (the ray's meeting point with the plane, no farther than the visible ground), the rest is left to GEN3C
    if LEVEL_ORBIT or a.own_scene:
        nn, dd = plane; uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5); rays = np.stack([uu, vv, np.ones_like(uu)], -1) @ np.linalg.inv(K0).T
        gin = M0 & ~Rm & (np.abs(P0 @ nn + dd) < 0.012 * size); zg = float(np.percentile(P0[gin][:, 2], 98)) if gin.sum() > 100 else 0.0
        tp = -dd / (rays @ nn); zp = tp * rays[..., 2]; fillm = Rm & (tp > 0) & (zp < 1.05 * zg)
        if a.no_ground_fill:
            fillm = np.zeros_like(Rm)
        P0n = P0.copy(); P0n[fillm] = rays[fillm] * tp[fillm][:, None]; M0n = (M0 & ~Rm) | fillm
        Zs = dict(Zf); img = Z["images_key_frames"].copy(); img[0] = (erased.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1).astype(img.dtype)
        pk = Zf["points_key_frames"].copy(); pk[0] = P0n.astype(pk.dtype); mk = Z["mask_key_frames"].copy(); mk[0, 0] = M0n.astype(mk.dtype); mk[1, 0] = 0
        Zs.update(images_key_frames=img, points_key_frames=pk, mask_key_frames=mk); np.savez(os.path.join(a.out, "cache_scene.npz"), **Zs)
        rep["ground_refilled_points"] = int(fillm.sum())
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
