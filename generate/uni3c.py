"""Unguided Uni3C video: the input image and caption, orbited 360 degrees by Uni3C's own orbit preset.

Runs Uni3C's two released scripts unchanged, from the Uni3C checkout:
1. cam_render.py --traj_type orbit --nframe 81: Depth Pro depth of the input image and the rendered preview along
   the orbit. The orbit circles the median depth of the object (TRACER mask) and turns 360 degrees in 81 frames.
2. cam_control.py --nframe 81: the video, conditioned on the preview (Wan2.1-I2V-14B-720P, 40 steps,
   guidance 5, Uni3C's default empty negative prompt). Seeds: 1024 (first) and 1124 (second).
The caption is passed on one line: line breaks become spaces and runs of spaces become one space.

Inputs:  the input image and the caption file.
Outputs: OUT_DIR/result.mp4 (81 frames, 16 fps, 800 x 448) and Uni3C's preview files in OUT_DIR.

    python -m generate.uni3c --uni3c UNI3C_DIR --image INPUT.png --caption CAPTION.txt --out-dir OUT_DIR --seed 1024
"""
import argparse
import os
import re
import subprocess
import sys

SEEDS = (1024, 1124)
FRAMES = 81


def one_line(caption):
    return re.sub(" +", " ", caption.replace("\n", " "))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--uni3c", required=True, help="the Uni3C checkout")
    ap.add_argument("--image", required=True)
    ap.add_argument("--caption", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=SEEDS[0])
    a = ap.parse_args()
    image, out = os.path.abspath(a.image), os.path.abspath(a.out_dir)
    os.makedirs(out, exist_ok=True)
    prompt = one_line(open(a.caption).read())
    subprocess.run([sys.executable, "-u", "cam_render.py", "--reference_image", image, "--output_path", out,
                    "--traj_type", "orbit", "--nframe", str(FRAMES)], cwd=a.uni3c, check=True)
    cmd = [sys.executable, "-u", "cam_control.py", "--reference_image", image, "--render_path", out,
           "--output_path", os.path.join(out, "result.mp4"), "--prompt", prompt, "--nframe", str(FRAMES)]
    if a.seed != SEEDS[0]:
        cmd += ["--seed", str(a.seed)]      # cam_control.py's default seed is the first seed
    subprocess.run(cmd, cwd=a.uni3c, check=True)


if __name__ == "__main__":
    main()
