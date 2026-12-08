"""Unguided RealCam-I2V video: the input image and caption with the 81-pose orbit of generate/trajectory.py.

Calls RealCam-I2V's released inference class (finetune/image_to_video.py, Image2Video.get_image) unchanged, with
the released 50k-step model on CogVideoX1.5-5B: 81 frames at 1360 x 768, 50 steps, text guidance 5, camera
guidance 1, trace scale 1, no scene-constrained noise shaping, and a CogVideoX-style negative prompt.
Seeds: 1234 (first) and 1334 (second). The camera file is registered under the name orbit360_81 in a camera-pose
list written next to the output, so no file of the RealCam-I2V checkout is changed.

Inputs:  the input image, the caption file and the camera file (python -m generate.trajectory --model realcam_i2v).
Outputs: OUT_DIR/<name>.mp4 (81 frames, 16 fps).

    python -m generate.realcam_i2v --realcam REALCAM_DIR --image INPUT.png --caption CAPTION.txt \
        --camera orbit360_81.txt --out-dir OUT_DIR --name OBJECT_ID --seed 1234
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

MODEL = "cogvideox1.5_controlnetxs_realcam-i2v_50k"
SEEDS = (1234, 1334)
NEGATIVE = ("The video is not of a high quality, it has a low resolution. Watermark present in each frame. "
            "The background is solid. Strange body and strange trajectory. Distorted objects.")
SETTINGS = dict(steps=50, trace_extract_ratio=1.0, trace_scale_factor=1.0, camera_cfg=1.0, text_cfg=5.0,
                noise_shaping=False, preview_video=None, noise_shaping_minimum_timesteps=900, video_shape=(81, 768, 1360))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--realcam", required=True, help="the RealCam-I2V checkout")
    ap.add_argument("--image", required=True)
    ap.add_argument("--caption", required=True)
    ap.add_argument("--camera", required=True, help="camera file from generate.trajectory")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True, help="output file name without .mp4")
    ap.add_argument("--seed", type=int, default=SEEDS[0])
    a = ap.parse_args()
    out = os.path.abspath(a.out_dir)
    os.makedirs(out, exist_ok=True)
    poses = os.path.join(out, "camera_poses.json")
    with open(poses, "w") as f:
        json.dump({"orbit360_81": os.path.abspath(a.camera)}, f)
    prompt = open(a.caption).read().strip()
    img = np.array(Image.open(a.image).convert("RGB"))

    finetune = os.path.join(os.path.abspath(a.realcam), "finetune")
    sys.path[:0] = [os.path.dirname(finetune), finetune]     # the repository root first, as the model code imports `finetune.*`
    os.chdir(finetune)                       # the model list and checkpoints are given relative to this folder
    from image_to_video import Image2Video
    i2v = Image2Video(result_dir=out, model_meta_path="demo/models.json", camera_pose_meta_path=poses, save_fps=16, device="cuda")
    path = i2v.get_image(model_name=MODEL, ref_img=img, prompt=prompt, negative_prompt=NEGATIVE, camera_pose_type="orbit360_81",
                         seed=a.seed, **SETTINGS)
    shutil.move(path, os.path.join(out, f"{a.name}.mp4"))


if __name__ == "__main__":
    main()
