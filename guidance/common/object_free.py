"""Rebuild an object-free image (the input image with the original object erased) from its released erase region.

The object-free images of the familiar objects and the Truck are released as erase regions (binary masks, 960 x 540,
non-zero = erase). This step rebuilds each one from the input image, as RealCam-I2V's erase step does (`guidance/realcam_i2v/erase.py` calls it): the input image is resized to
960 x 540 (area interpolation) and filled with LaMa (big-lama, TorchScript, on the CPU) inside the region, with the
second pass where the scene names one. On our machines this gives the files we used, byte for byte.

    python -m guidance.common.object_free --input_image input.png --erase_region erase_region.png --lama big-lama.pt \\
        --out object_free.png [--dark_refill] [--dark_refill_top_rows 60]
"""
import argparse

import cv2
import numpy as np

from .lama import Lama


def dark_refill(lama, clean, cut):
    """Re-fill the pixels inside the region that are darker than 0.6 x the ring's median (twice at most)."""
    for _ in range(2):
        gc = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY).astype(np.float32)
        ring = (cv2.dilate(cut.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & ~cut
        blob = (gc < 0.6 * np.median(gc[ring])) & cut
        blob = cv2.morphologyEx(blob.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        if blob.sum() < 200:
            break
        blob = cv2.dilate(blob.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        clean = lama.fill(clean, blob)
    return clean


def dark_refill_top(lama, clean, cut, rows):
    """Re-fill, once, the pixels of the region within the top `rows` rows that are darker than 0.6 x the band's median."""
    gc = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY).astype(np.float32)
    band = np.zeros(cut.shape, bool)
    band[:rows] = True
    blob = (gc < 0.6 * np.median(gc[band & cut])) & band & cut
    blob = cv2.dilate(blob.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if blob.any():
        clean = lama.fill(clean, blob)
    return clean


def object_free(input_image, erase_region, lama_path, dark=False, top_rows=0):
    photo = cv2.cvtColor(cv2.resize(cv2.imread(input_image), (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    cut = cv2.imread(erase_region, cv2.IMREAD_GRAYSCALE) > 127
    assert cut.shape == (540, 960), cut.shape
    lama = Lama(lama_path, device="cpu", threads=16)
    clean = lama.fill(photo, cut)
    if dark:
        clean = dark_refill(lama, clean, cut)
    if top_rows:
        clean = dark_refill_top(lama, clean, cut, int(top_rows))
    return clean


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input_image", required=True, help="the benchmark input image")
    ap.add_argument("--erase_region", required=True)
    ap.add_argument("--lama", required=True, help="big-lama TorchScript file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dark_refill", action="store_true", help="re-fill the dark pixels left inside the region (twice at most)")
    ap.add_argument("--dark_refill_top_rows", type=int, default=0, help="re-fill the dark pixels of the region's top rows")
    a = ap.parse_args()
    clean = object_free(a.input_image, a.erase_region, a.lama, a.dark_refill, a.dark_refill_top_rows)
    cv2.imwrite(a.out, cv2.cvtColor(clean, cv2.COLOR_RGB2BGR))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
