"""SANA-WM step 1 and step 5: SANA-WM's first stage (60 denoising steps) along a camera path, with or without a guide.

This imports SANA-WM's released inference script (inference_video_scripts/inference_sana_wm.py) unchanged and calls its
pipeline (SanaWMPipeline.generate) for an image, a caption and a camera file: 481 frames at 16 fps, 60 steps, guidance 5,
flow-Euler sampler, the given seed, the intrinsics file mapped through SANA-WM's crop, refiner off.

Without --guide this is a plain SANA-WM run (step 1: the scene video, from the object-free image and the scene caption).
With --guide (step 5) two things are added, nothing else is changed:
  - the guide video is encoded with SANA-WM's VAE slot by slot, right after the input frame: slot k (k = 1..60) is the
    second latent of the 9-frame clip 8(k-1) .. 8k (the VAE is causal);
  - at every denoising step whose timestep is t >= --hold_t (600 of 1000; 52 of the 60 steps), before the model is
    called, every latent cell of slots 1..60 (`cells_full`) is set to the guide latent noised to the current level:
        latent = (1 - t/1000) * guide + (t/1000) * noise,
    with fresh noise from its own generator (seed + 7777), so SANA-WM's own starting noise is the same as without the
    guide. The input frame (slot 0) is kept as SANA-WM keeps it. The remaining steps are unguided.
The hold is installed by wrapping SANA-WM's flow-Euler `sample` (the hold for step 0) and its scheduler's `step` (the
hold for each following step is applied to the step's output, which is what the next step starts from).

Outputs (in --out): <name>_latent.pt (the stage-1 latent) + <name>_latent.json (prompt, seed, fps: what refine.py needs)
                    and <name>_generated.mp4 (the stage-1 latent decoded by SANA-WM's VAE; the scene video of step 1)
Command line:
  python -m guidance.sana_wm.generate --sana_root Sana --image IN.png --caption CAPTION.txt \
      --camera_path work/<video>/camera_path.npy --intrinsics intrinsics.npy --seed 42 --out work/<video> --name guided \
      [--guide work/<video>/guide.npz]
Needs one GPU with 48 GB.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HOLD_T = 600.0


def load_sana(sana_root):
    """SANA-WM's inference script as a module (unchanged)."""
    sys.path.insert(0, sana_root)
    spec = importlib.util.spec_from_file_location(
        "inference_sana_wm", os.path.join(sana_root, "inference_video_scripts", "inference_sana_wm.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    return M


def install_guide(M, pipe, guide_path, num_frames, seed, hold_t):
    """Encode the guide right after the input frame and hold it in the latents while t >= hold_t (see the docstring)."""
    from diffusion.scheduler import flow_euler_sampler as fes
    g = np.load(guide_path)
    frames, cells, full = g["frames"], g["cells"], g["cells_full"]
    assert frames.shape[0] == num_frames and cells.shape == full.shape and not cells[0].any() and not full[0].any()
    state = {}
    encode_guide_after_input_frame(M, pipe, frames, full, seed, state)
    hold_guide(fes.LTXFlowEuler, state, hold_t)
    return state


def encode_guide_after_input_frame(M, pipe, frames, full, seed, state):
    """Wrap SANA-WM's vae_encode once: right after it encodes the input frame (the first call inside stage 1), encode the
    guide slot by slot with the same VAE and fill state["lat"] (1, C, 61, h, w), state["mask"] and state["gen"]."""
    import torch
    vae_encode = M.vae_encode

    def encode_then_guide(vae_type, vae, x, *args, **kw):
        lat = vae_encode(vae_type, vae, x, *args, **kw)
        dev = kw.get("device", x.device)
        lats = [lat.to(pipe.weight_dtype)]
        for k in range(1, full.shape[0]):
            clip = torch.from_numpy(frames[8 * (k - 1): 8 * k + 1]).float().div(127.5).sub(1.0).permute(3, 0, 1, 2).unsqueeze(0)
            lk = vae_encode(vae_type, vae, clip.to(dev, pipe.vae_dtype), device=dev).to(pipe.weight_dtype)
            assert lk.shape[2] == 2, lk.shape
            lats.append(lk[:, :, 1:2])
        state["lat"] = torch.cat(lats, 2)
        state["mask"] = torch.from_numpy(full).to(dev)[None, None]
        state["gen"] = torch.Generator(device=dev).manual_seed(seed + 7777)
        M.vae_encode = vae_encode                             # one-shot
        return lat

    M.vae_encode = encode_then_guide


def hold_guide(sampler_cls, state, hold_t):
    """Wrap the sampler's `sample`: at every step with t >= hold_t the cells of state["mask"] start from
    (1 - t/1000) * state["lat"] + (t/1000) * noise (noise from state["gen"], one draw of the latent's shape per held step).
    Step 0 is held before the loop; each later step is held on the output of the step before it."""
    import torch
    from diffusers.utils.torch_utils import randn_tensor
    from diffusion.scheduler import flow_euler_sampler as fes
    sample = sampler_cls.sample

    def held(t, dtype):
        s = float(t) / 1000.0
        nz = randn_tensor(state["lat"].shape, generator=state["gen"], device=state["lat"].device, dtype=dtype)
        return (1.0 - s) * state["lat"] + s * nz

    def sample_with_guide(self, latents, steps=28, generator=None):
        assert "lat" in state and state["lat"].shape == latents.shape and state["lat"].dtype == latents.dtype
        timesteps, _ = fes.retrieve_timesteps(self.scheduler, steps, self.condition.device, None)
        dtype, mask = latents.dtype, state["mask"]
        B, C = latents.shape[:2]
        step = self.scheduler.step
        count = {"i": 0, "held": 0}

        def step_then_hold(model_output, timestep, smp, *args, **kw):
            out = step(model_output, timestep, smp, *args, **kw)
            i = count["i"]
            count["i"] += 1
            assert float(timestep) == float(timesteps[i])
            if i + 1 < len(timesteps) and float(timesteps[i + 1]) >= hold_t:
                prev = out[0]                                  # (B, frames x h x w, C)
                v = held(timesteps[i + 1], dtype).reshape(B, C, -1).transpose(1, 2)
                m = mask.reshape(1, 1, -1).transpose(1, 2)
                out = (torch.where(m, v, prev),) + tuple(out[1:])
                count["held"] += 1
            return out

        if float(timesteps[0]) >= hold_t:
            latents = torch.where(mask, held(timesteps[0], dtype), latents)
            count["held"] += 1
        self.scheduler.step = step_then_hold
        try:
            res = sample(self, latents, steps=steps, generator=generator)
        finally:
            del self.scheduler.step
        assert count["i"] == len(timesteps)
        state["held_steps"], state["steps"] = count["held"], len(timesteps)
        return res

    sampler_cls.sample = sample_with_guide


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sana_root", required=True, help="SANA-WM checkout (the Sana repository)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--caption", required=True, help="text file")
    ap.add_argument("--camera_path", required=True, help="(481, 4, 4) camera-to-world .npy")
    ap.add_argument("--intrinsics", required=True, help="3x3 .npy")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--guide", default="", help="guide.npz from build_guide.py; empty = plain SANA-WM run")
    ap.add_argument("--hold_t", type=float, default=HOLD_T)
    ap.add_argument("--frames", type=int, default=481)
    a = ap.parse_args()

    M = load_sana(a.sana_root)
    import torch
    from PIL import Image
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert not (out_dir / f"{a.name}_latent.pt").exists(), "not overwritten"
    logger = M.get_root_logger()
    device = torch.device("cuda")

    image = Image.open(a.image).convert("RGB")
    prompt = open(a.caption).read().strip()
    ns = argparse.Namespace(action=None, camera=a.camera_path, translation_speed=0.055, rotation_speed_deg=1.2)
    c2w_full = M._resolve_trajectory(ns)
    num_frames = M._snap_num_frames(min(a.frames, c2w_full.shape[0]), 8, upper_bound=c2w_full.shape[0])
    c2w = c2w_full[:num_frames]
    cropped, src_size, resized_size, crop_offset = M.resize_and_center_crop(image)
    intrinsics = M.transform_intrinsics_for_crop(M.load_intrinsics(a.intrinsics, num_frames), src_size, resized_size, crop_offset)
    config = M.pyrallis.parse(config_class=M.InferenceConfig, config_path=M.resolve_hf_path(M.HF_DEFAULTS["config"]), args=[])
    pipe = M.SanaWMPipeline(config=config, model_path=M.resolve_hf_path(M.HF_DEFAULTS["model_path"]), device=device,
                            refiner=None, offload_vae=True, offload_refiner=True, logger=logger)
    params = M.GenerationParams(num_frames=num_frames, fps=16, step=60, cfg_scale=5.0, flow_shift=None, seed=a.seed,
                                negative_prompt="", sampling_algo="flow_euler_ltx")
    state = install_guide(M, pipe, a.guide, num_frames, a.seed, a.hold_t) if a.guide else None
    if getattr(pipe, "vae", None) is None:
        pipe._build_vae()
    out = pipe.generate(cropped, prompt, c2w, intrinsics, params)

    torch.save(out["latent"], out_dir / f"{a.name}_latent.pt")
    man = {"name": a.name, "latent_file": f"{a.name}_latent.pt", "latent_shape": list(out["latent"].shape),
           "prompt": prompt, "prompt_sha1": hashlib.sha1(prompt.encode()).hexdigest()[:12], "seed": a.seed,
           "fps": params.fps, "num_frames": num_frames, "sink_size": 1, "guide": a.guide, "hold_t": a.hold_t}
    if state is not None:
        man["guided_steps"] = f"{state['held_steps']} of {state['steps']}"
    with open(out_dir / f"{a.name}_latent.json", "w") as f:
        json.dump(man, f, indent=2)
    M.write_video(out_dir, a.name, out["video"], params.fps, logger)
    print(f"{a.name}: stage 1 done" + (f", guide held at {man['guided_steps']} steps" if state is not None else ""))


if __name__ == "__main__":
    main()
