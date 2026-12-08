"""Unguided SANA-WM video: the input image and caption with the 481-pose orbit of generate/trajectory.py.

Runs SANA-WM's released inference pipeline (inference_video_scripts/inference_sana_wm.py, SanaWMPipeline) unchanged,
with its released checkpoint, config and LTX-2 refiner: 481 frames at 16 fps (1280 x 704), 60 steps, guidance 5,
the flow_euler_ltx sampler, an empty negative prompt, and the refiner's 3 steps with the same seed. The refiner
drops the first latent frame, so the video has 480 frames. Seeds: 42 (first) and 142 (second).

The input image is resized and centre-cropped by the pipeline's own resize_and_center_crop. Every object uses the
same 3 x 3 intrinsics, INTRINSICS below (focal length 595.8768 px, principal point (500, 275)); the pipeline's
load_intrinsics and transform_intrinsics_for_crop map them to the crop.
The refiner needs more GPU memory than the 60 sampling steps (a 48 GB card is enough for the steps, not for the
refiner at 481 frames), so --stage sample saves the latent and --stage refine refines it, possibly on a larger
card; --stage both does both in one process.

Inputs:  the input image, the caption file and the poses (python -m generate.trajectory --model sana_wm).
Outputs: OUT_DIR/<name>.mp4 (480 frames); with --stage sample, OUT_DIR/<name>_latent.pt.

    python -m generate.sana_wm --sana SANA_DIR --image INPUT.png --caption CAPTION.txt --poses orbit481.npy \
        --out-dir OUT_DIR --name OBJECT_ID --seed 42 [--stage both|sample|refine]
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

SEEDS = (42, 142)
FRAMES = 481
INTRINSICS = np.array([[595.8768, 0.0, 500.0], [0.0, 595.8768, 275.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def load_inference(sana):
    sys.path.insert(0, sana)
    spec = importlib.util.spec_from_file_location("inference_sana_wm", os.path.join(sana, "inference_video_scripts", "inference_sana_wm.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    return M


def pipeline(M, seed, refine):
    import torch
    config = M.pyrallis.parse(config_class=M.InferenceConfig, config_path=M.resolve_hf_path(M.HF_DEFAULTS["config"]), args=[])
    refiner = M.RefinerSettings(root=M.HF_DEFAULTS["refiner_root"], gemma_root=M.HF_DEFAULTS["refiner_gemma_root"],
                                sink_size=1, seed=seed) if refine else None
    pipe = M.SanaWMPipeline(config=config, model_path=M.resolve_hf_path(M.HF_DEFAULTS["model_path"]), device=torch.device("cuda"),
                            refiner=refiner, offload_vae=True, offload_refiner=True, logger=M.get_root_logger())
    if getattr(pipe, "vae", None) is None:
        pipe._build_vae()
    return pipe, refiner


def params(M, num_frames, seed):
    return M.GenerationParams(num_frames=num_frames, fps=16, step=60, cfg_scale=5.0, flow_shift=None, seed=seed,
                              negative_prompt="", sampling_algo="flow_euler_ltx")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sana", required=True, help="the Sana checkout with SANA-WM")
    ap.add_argument("--image", required=True)
    ap.add_argument("--caption", required=True)
    ap.add_argument("--poses", required=True, help="(481, 4, 4) camera-to-world .npy from generate.trajectory")
    ap.add_argument("--intrinsics", default=None, help="3 x 3 intrinsics .npy (default: INTRINSICS)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=SEEDS[0])
    ap.add_argument("--stage", choices=["both", "sample", "refine"], default="both")
    a = ap.parse_args()
    import torch
    from PIL import Image
    M = load_inference(os.path.abspath(a.sana))
    out = Path(os.path.abspath(a.out_dir))
    out.mkdir(parents=True, exist_ok=True)
    if a.intrinsics is None:
        a.intrinsics = str(out / "intrinsics.npy")
        np.save(a.intrinsics, INTRINSICS)
    prompt = open(a.caption).read().strip()
    c2w_full = M._resolve_trajectory(argparse.Namespace(action=None, camera=a.poses, translation_speed=0.055, rotation_speed_deg=1.2))
    num_frames = M._snap_num_frames(min(FRAMES, c2w_full.shape[0]), 8, upper_bound=c2w_full.shape[0])
    p = params(M, num_frames, a.seed)
    latent_path = out / f"{a.name}_latent.pt"
    if a.stage in ("both", "sample"):
        pipe, _ = pipeline(M, a.seed, refine=a.stage == "both")
        cropped, src_size, resized_size, crop_offset = M.resize_and_center_crop(Image.open(a.image).convert("RGB"))
        intr = M.transform_intrinsics_for_crop(M.load_intrinsics(a.intrinsics, num_frames), src_size, resized_size, crop_offset)
        result = pipe.generate(cropped, prompt, c2w_full[:num_frames], intr, p)
        if a.stage == "both":
            M.write_video(out, a.name, result["video"], p.fps, M.get_root_logger())
            return
        torch.save(result["latent"], latent_path)
        return
    pipe, refiner = pipeline(M, a.seed, refine=True)
    with torch.inference_mode():
        video = pipe._refine(torch.load(latent_path, map_location="cpu").to(torch.device("cuda")), prompt, p, refiner)
    M.write_video(out, a.name, video, p.fps, M.get_root_logger())


if __name__ == "__main__":
    main()
