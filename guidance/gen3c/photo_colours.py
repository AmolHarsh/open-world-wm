"""Paint the input image's colours back into GEN3C's 3D cache (familiar objects).

For the familiar objects, `cache.npz` is released with every point position but without the input image's colours.
This step puts the colours back from the input image (the benchmark file). It runs on a CPU in a few seconds.

Slot 0 holds the input image as GEN3C prepares it for its depth step (`gen3c_single_image._predict_moge_depth`):
resized to 1280x720 with OpenCV, then bilinearly to 1280x704. The stored values differ from a CPU run of that step in
about 0.1% of the values, by less than 1e-5 (float rounding). `slot0_rounding_index` and `slot0_rounding_delta` hold
those differences, so the result is the cache we used, bit for bit. The first `slot1_photo_points` points of slot 1
are the input image's own surface of the object, and each takes the colour of the slot-0 pixel it lies on.

    python -m guidance.gen3c.photo_colours --cache cache.npz --input_image input.png --out cache_full.npz

The script compares the md5 of the rebuilt colours with `images_md5`. A mismatch means a different input image, or a
CPU whose bilinear resize rounds differently from ours (the difference is then below 1e-5).
"""
import argparse
import hashlib

import cv2
import numpy as np
import torch
import torch.nn.functional as F

EXTRA = ("slot0_rounding_index", "slot0_rounding_delta", "slot1_photo_points", "images_md5")


def gen3c_image(path, h=704, w=1280):
    """The image lines of GEN3C's _predict_moge_depth on the CPU: (3, h, w) float32 in [-1, 1]."""
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    t = torch.tensor(cv2.resize(rgb, (1280, 720)) / 255.0, dtype=torch.float32).permute(2, 0, 1)
    t = F.interpolate(t.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
    return (t.unsqueeze(0).unsqueeze(1) * 2 - 1)[0, 0].numpy()


def photo_pixels(Z, n):
    """Pixel (row, column) under each of the first n points of slot 1, in the input camera."""
    K = Z["K_key_frames"][0].astype(np.float64)
    P = Z["points_key_frames"][1].reshape(-1, 3)[:n].astype(np.float64)
    u = np.round(K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2]).astype(np.int64)
    v = np.round(K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]).astype(np.int64)
    return v, u


def images_md5(images):
    return hashlib.md5(np.ascontiguousarray(images).tobytes()).hexdigest()


def repaint(cache, input_image):
    """Returns the full cache (dict of arrays) and whether its colours match `images_md5`."""
    z = np.load(cache)
    Z = {k: z[k] for k in z.files}
    if "slot1_photo_points" not in Z:
        raise SystemExit(f"{cache} already holds its colours")
    idx, delta = Z.pop("slot0_rounding_index"), Z.pop("slot0_rounding_delta")
    n, want = int(Z.pop("slot1_photo_points")), str(Z.pop("images_md5"))
    I = Z["images_key_frames"].copy()
    img = gen3c_image(input_image, *I.shape[-2:])
    flat = img.reshape(-1).astype(np.float64)
    flat[idx] += delta
    I[0] = flat.astype(np.float32).reshape(img.shape)
    v, u = photo_pixels(Z, n)
    c1 = I[1].reshape(3, -1).copy()
    c1[:, :n] = I[0][:, v, u]
    I[1] = c1.reshape(I[1].shape)
    Z["images_key_frames"] = I
    return Z, images_md5(I) == want


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", required=True, help="released cache.npz without the input image's colours")
    ap.add_argument("--input_image", required=True, help="the benchmark input image")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Z, exact = repaint(a.cache, a.input_image)
    np.savez(a.out, **Z)
    print(f"wrote {a.out}; colours {'match the released md5' if exact else 'DIFFER from the released md5 (see the module help)'}")


if __name__ == "__main__":
    main()
