"""Stage 1. The input image with the original object erased.

The input image is resized to 960 x 540 (area interpolation) and filled with LaMa (big-lama, TorchScript, on the CPU)
inside the object's erase region, a binary mask released with the guidance assets. The region covers the object and,
where the input image shows them, its cast shadow, its reflection and a statue's pedestal. For some objects a second
pass re-fills the pixels inside the region that came out darker than 0.6 x the median of the ring round the region
(at most twice), or, for one object, the dark pixels of the region's top rows.

Input:  the input image, <assets>/<erase_region> (960 x 540, non-zero = erase), the big-lama TorchScript file
Output: <work>/<object>/input_erased.png (960 x 540)

Command (CPU):
  python -m guidance.realcam_i2v.erase --object ID_red_car --benchmark benchmark --assets guidance_assets \
      --work work/realcam_i2v --lama big-lama.pt
"""
import argparse
import os

import cv2

from ..common.object_free import object_free
from . import common as C


def erase(obj, opt, benchmark, assets, work, lama_path):
    clean = object_free(C.input_image(benchmark, obj), os.path.join(assets, opt["erase_region"]), lama_path,
                        dark=bool(opt.get("erase_dark_refill")), top_rows=opt.get("erase_dark_refill_top_rows", 0))
    cv2.imwrite(os.path.join(C.work_dir(work, obj), "input_erased.png"), cv2.cvtColor(clean, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--object", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--lama", required=True, help="big-lama TorchScript file")
    ap.add_argument("--videos", default=None)
    a = ap.parse_args()
    v = C.load_videos(a.videos)
    erase(a.object, C.object_options(v, a.object), a.benchmark, a.assets, a.work, a.lama)


if __name__ == "__main__":
    main()
