"""Unguided GEN3C video: the input image and caption, orbited 360 degrees around the median depth of the input image.

1. The orbit npz. GEN3C's own MoGe depth estimate of the input image (gen3c_single_image._predict_moge_depth,
   MoGe ViT-L, 1280 x 704) gives the radius d: the median depth over the valid pixels (depth below 900). The input
   camera sits at the origin looking along +z; the camera of frame i is at (d sin t, 0, d - d cos t),
   t = 360 i / 120 degrees, and looks at (0, 0, d). Poses are made with GEN3C's look_at_matrix and
   apply_transformation; since look_at_matrix stores the negated camera position as the translation, the
   translation is then rewritten as -R @ position, a true world-to-camera matrix.
2. The video. GEN3C's released gen3c_multiview.py with the npz: GEN3C-Cosmos-7B, 121 frames, 35 steps, guidance 1,
   foreground masking on, guardrail off, prompt upsampler off (the caption on one line), the rendered preview
   saved next to the generated video. Seeds: 1 (first) and 101 (second).

Inputs:  the input image and the caption file.
Outputs: OUT_DIR/orbit.npz and OUT_DIR/<name>.mp4 (2560 x 704: the preview on the left, the generated video on the
         right; only the right 1280 columns are graded).

    python -m generate.gen3c --gen3c GEN3C_DIR --checkpoints GEN3C_CHECKPOINTS --image INPUT.png --caption CAPTION.txt \
        --out-dir OUT_DIR --name OBJECT_ID --seed 1
"""
import argparse
import math
import os
import re
import subprocess
import sys

import numpy as np

FRAMES = 121
SEEDS = (1, 101)
H, W = 704, 1280


def true_world_to_camera(w2cs):
    """look_at_matrix stores t = -camera position; a world-to-camera matrix needs t = -R @ position (float32)."""
    w2cs = w2cs.copy()
    R, pos = w2cs[:, :3, :3], -w2cs[:, :3, 3]
    w2cs[:, :3, 3] = -np.einsum("...ij,...j->...i", R, pos)
    return w2cs


def orbit_npz(gen3c, image, out):
    sys.path.insert(0, gen3c)
    import torch
    from moge.model.v1 import MoGeModel
    from cosmos_predict1.diffusion.inference.camera_utils import apply_transformation, look_at_matrix
    from cosmos_predict1.diffusion.inference.gen3c_single_image import _predict_moge_depth

    dev = torch.device("cuda")
    moge = MoGeModel.from_pretrained("Ruicheng/moge-vitl").to(dev)
    img, depth, mask, w2c, K = _predict_moge_depth(image, H, W, dev, moge)
    dv, mv = depth.reshape(-1), mask.reshape(-1) > 0.5
    d = float(torch.median(dv[mv & (dv < 900)]).item())
    target = torch.tensor([0.0, 0.0, d], device=dev)
    mats = []
    for i in range(FRAMES):
        t = math.radians(360.0) * i / (FRAMES - 1)
        mats.append(look_at_matrix(torch.tensor([d * math.sin(t), 0.0, d - d * math.cos(t)], device=dev), target))
    traj = true_world_to_camera(apply_transformation(torch.stack(mats), w2c[0, 0]).cpu().numpy().astype(np.float32))
    # the object centre (0, 0, d) must sit d in front of the camera at every frame
    zc = [float((traj[i] @ np.array([0.0, 0.0, d, 1.0]))[2]) for i in (0, 30, 60, 90)]
    assert all(abs(z - d) < 0.05 * d for z in zc), zc
    np.savez(out,
             images_key_frames=img[:, 0].cpu().numpy().astype(np.float32),
             depth_key_frames=depth[:, 0].cpu().numpy().astype(np.float32),
             mask_key_frames=mask[:, 0].cpu().numpy().astype(np.float32),
             K_key_frames=K[:, 0].cpu().numpy().astype(np.float32),
             w2cs_key_frames=w2c[:, 0].cpu().numpy().astype(np.float32),
             w2cs_all=traj,
             Ks_all=K[0, 0].unsqueeze(0).repeat(FRAMES, 1, 1).cpu().numpy().astype(np.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen3c", required=True, help="the GEN3C checkout")
    ap.add_argument("--checkpoints", required=True, help="GEN3C checkpoint folder")
    ap.add_argument("--image", required=True)
    ap.add_argument("--caption", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True, help="output file name without .mp4")
    ap.add_argument("--seed", type=int, default=SEEDS[0])
    a = ap.parse_args()
    gen3c, out = os.path.abspath(a.gen3c), os.path.abspath(a.out_dir)
    os.makedirs(out, exist_ok=True)
    npz = os.path.join(out, "orbit.npz")
    orbit_npz(gen3c, os.path.abspath(a.image), npz)
    prompt = re.sub(" +", " ", open(a.caption).read().replace("\n", " "))
    cmd = [sys.executable, "cosmos_predict1/diffusion/inference/gen3c_multiview.py", "--checkpoint_dir", os.path.abspath(a.checkpoints),
           "--npz_path", npz, "--num_video_frames", str(FRAMES), "--video_save_folder", out, "--video_save_name", a.name,
           "--prompt", prompt, "--seed", str(a.seed), "--foreground_masking", "--disable_prompt_upsampler", "--disable_guardrail",
           "--save_buffer", "--offload_diffusion_transformer", "--offload_tokenizer", "--offload_text_encoder_model"]
    subprocess.run(cmd, cwd=gen3c, env=dict(os.environ, PYTHONPATH=gen3c), check=True)


if __name__ == "__main__":
    main()
