"""The 3D asset as 3D Gaussians: reading the PLY, rotations, and rendering with gsplat. Shared by all five models.

The 3D asset is a binary little-endian PLY of 3D Gaussians as TRELLIS writes it: x, y, z, f_dc_0..2 (base colour),
opacity (logit), scale_0..2 (log), rot_0..3 (quaternion w, x, y, z). Only `render` needs a GPU (gsplat).
"""
import numpy as np

SH_C0 = 0.28209479177387814   # degree-0 spherical-harmonic constant: colour = 0.5 + SH_C0 * f_dc


def read_ply(path):
    """All vertex properties of a binary little-endian PLY as a structured array (every property float32)."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        n = int(next(h.split()[2] for h in header if h.startswith("element vertex")))
        props = [(h.split()[2], "<f4") for h in header if h.startswith("property")]
        return np.frombuffer(f.read(n * 4 * len(props)), dtype=np.dtype(props), count=n)


def read_asset(path):
    """The Gaussians in float64: centres `xyz`, colour coefficients `fdc`, opacity logits `op`, and, where the file has
    them, log scales `ls` and unit quaternions `q` (w, x, y, z)."""
    g = read_ply(path)
    out = {"xyz": np.stack([g["x"], g["y"], g["z"]], 1).astype(np.float64),
           "fdc": np.stack([g[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float64),
           "op": g["opacity"].astype(np.float64)}
    if "scale_0" in g.dtype.names:
        out["ls"] = np.stack([g[f"scale_{i}"] for i in range(3)], 1).astype(np.float64)
        q = np.stack([g[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
        out["q"] = q / np.linalg.norm(q, axis=1, keepdims=True)
    return out


def quat_to_matrix(q):
    """Unit quaternions (w, x, y, z), shape (n, 4) -> rotation matrices (n, 3, 3)."""
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def rotation_between(a, b, opposite="half_turn"):
    """The smallest rotation that turns direction a into direction b.

    When a and b are parallel this is the identity. When they point opposite ways the rotation is not unique:
    `opposite="half_turn"` turns half a circle about an axis normal to a (SolarWM); `"identity"` returns the
    identity (RealCam-I2V)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = np.linalg.norm(v)
    if s < 1e-12:
        if c > 0 or opposite == "identity":
            return np.eye(3)
        from scipy.spatial.transform import Rotation
        p = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
        return Rotation.from_rotvec(np.pi * p / np.linalg.norm(p)).as_matrix()
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def render(mu, cov, opacity, colour, w2c, K, width, height, device="cuda", chunk=9, depth=False, as_uint8=False):
    """Render the Gaussians (world axes) on every camera with gsplat, `chunk` cameras at a time.

    w2c: world-to-camera 4x4 matrices (OpenCV axes). K: one 3x3 intrinsics matrix for all cameras, or one per camera.
    Returns the colour divided by alpha, clamped to 0-1, and alpha:
      as_uint8=False: rgb (n, H, W, 3) float32 in 0-255 and alpha (n, H, W) float32 in 0-1;
      as_uint8=True:  both rounded to uint8 (rgb 0-255, alpha 0-255).
    With depth=True (float output only) the expected depth (n, H, W) is returned as a third array."""
    import torch
    from gsplat import rasterization
    assert not (depth and as_uint8)
    mt = torch.tensor(mu, dtype=torch.float32, device=device)
    cvt = torch.tensor(cov, dtype=torch.float32, device=device)
    ot = torch.tensor(opacity, dtype=torch.float32, device=device)
    ct = torch.tensor(colour, dtype=torch.float32, device=device)
    K = np.asarray(K)
    one_K = K.ndim == 2
    if one_K:
        Kt = torch.tensor(K, dtype=torch.float32, device=device)
    rgb, alpha, dep = [], [], []
    for a in range(0, len(w2c), chunk):
        vm = torch.tensor(np.asarray(w2c[a:a + chunk]), dtype=torch.float32, device=device)
        nb = len(vm)
        kk = Kt[None].expand(nb, 3, 3) if one_K else torch.tensor(K[a:a + chunk], dtype=torch.float32, device=device)
        with torch.no_grad():
            img, al, _ = rasterization(mt, None, None, ot, ct, vm, kk, width, height, covars=cvt, near_plane=0.05,
                                       packed=False, rasterize_mode="antialiased", render_mode="RGB+ED" if depth else "RGB")
        al = al[..., 0].clamp(0, 1)
        un = img[..., :3] / al[..., None].clamp(min=1e-4)
        if as_uint8:
            rgb.append((un.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())
            alpha.append((al * 255 + 0.5).byte().cpu().numpy())
        else:
            rgb.append(un.clamp(0, 1).cpu().numpy() * 255)
            alpha.append(al.cpu().numpy())
        if depth:
            dep.append(img[..., 3].cpu().numpy())
    out = (np.concatenate(rgb), np.concatenate(alpha))
    return out + ((np.concatenate(dep),) if depth else ())
