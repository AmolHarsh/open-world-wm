"""Stage 6. The guided video.

RealCam-I2V runs on the input image and the caption along the orbit camera file of stage 3. Its scene preview is the
guide video of stage 5, held over the whole frame while t >= 600, which is the first 20 of the 50 denoising steps; the
model generates the remaining steps unguided. Seeds: 1234 for seed 1, 1334 for seed 2.

Inputs:  the input image and caption, <work>/<object>/cameras/orbit.txt, <work>/<object>/guide.mp4
Output:  <work>/<object>/guided_s<seed>.mp4 (81 frames, 1360 x 768, 16 fps)

Command (one GPU; about 30 min on an A6000):
  python -m guidance.realcam_i2v.final --object ID_red_car --seed 1 --benchmark benchmark --work work/realcam_i2v \
      --realcam RealCam-I2V/finetune
"""
import argparse
import os

from . import common as C
from .realcam_run import generate

T_NS_GUIDE = 600


def final(obj, seed, benchmark, work, realcam):
    W_ = os.path.abspath(C.work_dir(work, obj))
    generate(realcam, C.input_image(benchmark, obj), C.caption_file(benchmark, obj), os.path.join(W_, "cameras", "orbit.txt"),
             C.SEEDS[seed], os.path.join(W_, f"guided_s{seed}.mp4"), preview_mp4=os.path.join(W_, "guide.mp4"),
             t_ns=T_NS_GUIDE, mask="whole")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--object", required=True)
    ap.add_argument("--seed", type=int, choices=[1, 2], required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--realcam", required=True, help="the RealCam-I2V repository's finetune folder")
    a = ap.parse_args()
    final(a.object, a.seed, os.path.abspath(a.benchmark), os.path.abspath(a.work), a.realcam)


if __name__ == "__main__":
    main()
