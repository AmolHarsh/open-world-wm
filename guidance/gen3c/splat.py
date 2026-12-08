"""GEN3C's and Uni3C's 3D asset in world axes: centres, opacities, colours and covariances of its Gaussians, moved by a
similarity x -> A x + b. They work on the PLY fields from guidance.common.gaussians.read_ply, and keep the colour in
float32 as the released guides were made. Reading the PLY, the gsplat render and LaMa are in guidance/common/.
"""
import numpy as np

from guidance.common.gaussians import SH_C0

def centres(g):
    return np.stack([g["x"], g["y"], g["z"]], 1).astype(np.float64)


def opacity(g):
    return 1 / (1 + np.exp(-g["opacity"].astype(np.float64)))


def base_colour(g):
    """RGB in [0, 1] from the zero-order spherical-harmonic coefficients."""
    return np.clip(0.5 + SH_C0 * np.stack([g["f_dc_0"], g["f_dc_1"], g["f_dc_2"]], 1), 0, 1)


def covariances(g):
    """Per-Gaussian 3x3 covariance R diag(s^2) R^T in the asset's own frame."""
    sc = np.exp(np.stack([g["scale_0"], g["scale_1"], g["scale_2"]], 1).astype(np.float64))
    q = np.stack([g["rot_0"], g["rot_1"], g["rot_2"], g["rot_3"]], 1).astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    Rg = np.stack([1 - 2 * (y ** 2 + z ** 2), 2 * (x * y - w * z), 2 * (x * z + w * y),
                   2 * (x * y + w * z), 1 - 2 * (x ** 2 + z ** 2), 2 * (y * z - w * x),
                   2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x ** 2 + y ** 2)], 1).reshape(-1, 3, 3)
    return np.einsum("nij,nj,nkj->nik", Rg, sc ** 2, Rg)


def similarity_parts(A):
    """Split A = s R into the scale s and the rotation R (asserts that A is a similarity)."""
    s = float(np.cbrt(abs(np.linalg.det(A))))
    R = A / s
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6), "A is not a similarity"
    return s, R


def gaussians_in_world(g, A, b):
    """The asset's Gaussians moved by x -> A x + b (A = s R): means, covariances, opacities and colours."""
    s, R = similarity_parts(A)
    mu = centres(g) @ A.T + b
    cov = (s ** 2) * np.einsum("ij,njk,lk->nil", R, covariances(g), R)
    return mu, cov, opacity(g), base_colour(g)
