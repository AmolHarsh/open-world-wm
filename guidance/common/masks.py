"""Object masks shared by the guidance steps.

- `tracer_mask`: TRACER (salient-object masks) on an image, at the image's own size.
- `keep_large_pieces`: drops mask pieces smaller than a fraction of the largest piece, then fills holes.
- `main_group`: keeps the largest piece together with the pieces close to it.
- `matte_plain_background`: a fine mask for an object drawn on a smooth, plain background.

TRACER is the TracerUniversalB7 model of the carvekit package, with the weights `Carve/tracer_b7` from the Hugging Face Hub.
"""
import numpy as np
from PIL import Image
from scipy import ndimage

TRACER_SIZE = 512          # TRACER sees every image resized to 512 x 512
TRACER_THRESHOLD = 127.5   # on its 0-255 soft mask
GROUP_GAP = 0.012          # pieces closer than this fraction of the image diagonal belong to one group


def load_tracer(device="cpu"):
    from carvekit.ml.wrap.tracer_b7 import TracerUniversalB7
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id="Carve/tracer_b7", filename="tracer_b7.pth")
    return TracerUniversalB7(device=device, batch_size=1, model_path=path).eval()


def tracer_mask(seg, image):
    """Boolean object mask of a PIL RGB image at its own size (both resizes use Pillow's default filter)."""
    soft = seg([image.resize((TRACER_SIZE, TRACER_SIZE))])[0].resize(image.size)
    return np.array(soft) > TRACER_THRESHOLD


def keep_large_pieces(m, min_fraction=0.2):
    """Keep the pieces with at least `min_fraction` of the largest piece's pixels, then fill holes."""
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        keep = [i + 1 for i, s in enumerate(sizes) if s >= min_fraction * sizes.max()]
        m = np.isin(lab, keep)
    return ndimage.binary_fill_holes(m)


def main_group(m, gap_frac=GROUP_GAP):
    """The largest piece and every piece joined to it when all pieces are grown by `gap_frac` of the diagonal.

    This keeps thin parts that a mask splits off and drops far-away extras."""
    lab, n = ndimage.label(m)
    if n <= 1:
        return m
    big = 1 + int(np.argmax([(lab == i).sum() for i in range(1, n + 1)]))
    it = max(2, int(gap_frac * np.hypot(*m.shape)))
    glab, _ = ndimage.label(ndimage.binary_dilation(m, iterations=it))
    return m & (glab == glab[lab == big][0])


def matte_plain_background(image, tracer):
    """Object mask of a picture whose background is smooth and plain, such as a synthesized view.

    TRACER counts background seen through an open object (spokes, frames) as object. Here the background is
    modelled instead: a per-channel quadratic in (x, y) is fitted to pixels well away from the TRACER mask, and
    the object is every pixel whose colour differs from it by more than max(18, median + 5 x the robust spread)
    of the fit's residual, inside the TRACER mask grown by 2% of the diagonal. Specks under 30 pixels are dropped
    and the main group is kept.
    image: PIL RGB; tracer: boolean TRACER mask of the same image."""
    im = np.asarray(image.convert("RGB")).astype(np.float64)
    H, W = im.shape[:2]
    m = tracer
    if m.shape != (H, W):
        m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
    m = main_group(m)
    diag = np.hypot(H, W)
    far = ~ndimage.binary_dilation(m, iterations=max(3, int(0.03 * diag)))
    far[int(0.9 * H):, int(0.75 * W):] = False          # the bottom-right corner is left out of the fit
    ys, xs = np.mgrid[0:H, 0:W]
    x, y = xs / W - 0.5, ys / H - 0.5
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    sel = np.flatnonzero(far.ravel())
    sel = sel[np.random.default_rng(0).choice(len(sel), min(60000, len(sel)), replace=False)]
    Af = A.reshape(-1, 6)
    bg = np.zeros_like(im)
    for c in range(3):
        coef, *_ = np.linalg.lstsq(Af[sel], im.reshape(-1, 3)[sel, c], rcond=None)
        bg[..., c] = (Af @ coef).reshape(H, W)
    dist = np.linalg.norm(im - bg, axis=-1)
    noise = 1.4826 * np.median(np.abs(dist[far] - np.median(dist[far])))
    thr = max(18.0, 5.0 * noise + float(np.median(dist[far])))
    roi = ndimage.binary_dilation(m, iterations=max(3, int(0.02 * diag)))
    new = (dist > thr) & roi
    lab, n = ndimage.label(new)
    if n > 1:
        sizes = np.bincount(lab.ravel())
        keep = sizes >= 30
        keep[0] = False
        new = keep[lab]
    return main_group(new)
