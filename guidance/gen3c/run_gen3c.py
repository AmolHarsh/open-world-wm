"""GEN3C steps 2 and 4: run GEN3C on a 3D cache, without a guide (scene pass or first pass) or with the guide (guided run).

GEN3C's own inference script (cosmos_predict1/diffusion/inference/gen3c_multiview_points.py, which reads the 3D cache from
--npz_path) is imported unchanged. With --guide, two of GEN3C's functions are wrapped:
  - the tokenizer encodes the guide video once, as GEN3C encodes its cache renders (model.encode);
  - after each Euler step of the EDM sampler (35 steps, Karras schedule 80 -> 0.0002) the sample is held to the guide,
    x = G + sigma_next * z (G = guide latent, z = this run's initial noise), on the whole frame while sigma_next >= 2.44
    (steps 1-15) and on the object's latent cells while sigma_next >= 0.833 (steps 16-19); steps 20-35 run unguided.
    A latent cell belongs to the object when at least half of its 8x8x8 pixels are object pixels (guide "obj").
    Latent frame 0 is left to GEN3C's image condition.
The two noise levels are the flow-matching levels 0.83 and 0.625 used for the other models, at the same signal-to-noise
ratio in GEN3C's EDM scale: sigma = 0.5 t / (1 - t).
All other GEN3C arguments are passed through. The paper's runs used:
  --checkpoint_dir CKPT --npz_path CACHE --num_video_frames 121 --video_save_folder OUT --video_save_name NAME
  --prompt "CAPTION" --seed 1|101 --disable_prompt_upsampler --disable_guardrail --save_buffer
  --offload_diffusion_transformer --offload_tokenizer --offload_text_encoder_model
Command line (from the GEN3C repository root, with this repository on PYTHONPATH):
  python -m guidance.gen3c.run_gen3c --guide work/<video>/guide.npz -- <GEN3C arguments>
  python -m guidance.gen3c.run_gen3c -- <GEN3C arguments>          (scene pass / first pass)
Writes OUT/NAME.mp4 (GEN3C's output; the generated view is its last 1280 columns) and, with --guide, OUT/NAME_guide.json
(the steps held). Needs one GPU.
"""
import argparse
import json
import os
import runpy
import sys

GEN3C_SCRIPT = "cosmos_predict1.diffusion.inference.gen3c_multiview_points"


def object_cells(obj, latent_hw, pin_min):
    """Latent cells of the object: GEN3C's causal tokenizer keeps frame 0 alone and packs 8 frames and 8x8 pixels per cell.
    obj (T, H, W) bool -> (T_latent, h, w) float, 1 where at least pin_min of the cell's pixels are object; frame 0 is 0."""
    import torch
    import torch.nn.functional as F
    T_, H_, W_ = obj.shape; Tl = 1 + (T_ - 1) // 8
    ob = torch.from_numpy(obj).float(); blk = ob[1:].reshape(Tl - 1, 8, H_, W_).mean(1)
    cells = torch.zeros(Tl, latent_hw[0], latent_hw[1]); cells[1:] = (F.avg_pool2d(blk[:, None], 8)[:, 0] >= pin_min - 1e-6).float()
    return cells


def install_guide(guide_path, clear_sigma, pin_sigma, pin_min, record):
    import numpy as np
    import torch
    from cosmos_predict1.diffusion.inference.gen3c_pipeline import Gen3cPipeline
    from cosmos_predict1.diffusion.model.model_v2w import DiffusionV2WModel

    orig_encoding = Gen3cPipeline._run_tokenizer_encoding

    def encoding(self, image_or_video_path):
        cl = orig_encoding(self, image_or_video_path)
        if "G" not in record:   # the tokenizer is loaded here: encode the guide once
            gz = np.load(guide_path); comp, obj = gz["comp"], gz["obj"]; T_, H_, W_ = obj.shape
            assert (T_, H_, W_) == (self.num_video_frames, self.height, self.width), ((T_, H_, W_), self.num_video_frames, self.height, self.width)
            vid = torch.from_numpy(comp).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
            with torch.no_grad():
                G = self.model.encode(vid.to(**self.model.tensor_kwargs))
            Tl = G.shape[2]; assert Tl == 1 + (T_ - 1) // 8, (Tl, T_)
            cells = object_cells(obj, (G.shape[3], G.shape[4]), pin_min)
            record.update(G=G, cells=cells[None, None].to(G.device, G.dtype))
        return cl

    def generate_samples_from_batch(self, data_batch, guidance=1.5, seed=1, state_shape=None, n_sample=1, is_negative_prompt=False, num_steps=35,
                                    condition_latent=None, num_condition_t=None, condition_augment_sigma=None, add_input_frames_guidance=False):
        """GEN3C's DiffusionV2WModel.generate_samples_from_batch with the guide held after each scheduler step."""
        assert condition_latent is not None, "condition_latent should be provided"
        condition, uncondition = self._get_conditions(data_batch, is_negative_prompt, condition_latent, num_condition_t, add_input_frames_guidance)
        self.scheduler.set_timesteps(num_steps)
        if n_sample is None:
            n_sample = condition_latent.shape[0]
        xt = torch.randn(size=(n_sample,) + tuple(state_shape), **self.tensor_kwargs) * self.scheduler.init_noise_sigma
        assert not self.net.is_context_parallel_enabled, "the guide needs a single GPU"
        z = (xt / self.scheduler.init_noise_sigma).clone(); G = record["G"].to(xt.dtype)
        full = torch.ones_like(record["cells"]); full[:, :, 0] = 0
        assert G.shape == xt.shape, (G.shape, xt.shape)
        for k, t in enumerate(self.scheduler.timesteps):
            self.scheduler._init_step_index(t)
            sigma = self.scheduler.sigmas[self.scheduler.step_index].to(**self.tensor_kwargs)
            xt = xt.to(**self.tensor_kwargs)
            new_xt, latent, indicator = self._augment_noise_with_latent(xt, sigma, condition, condition_augment_sigma=condition_augment_sigma, seed=seed)
            new_xt = new_xt.to(**self.tensor_kwargs)
            new_xt_scaled = self.scheduler.scale_model_input(new_xt, timestep=t)
            t = t.to(**self.tensor_kwargs)
            net_output_cond = self.net(x=new_xt_scaled, timesteps=t, **condition.to_dict())
            net_output_uncond = self.net(x=new_xt_scaled, timesteps=t, **uncondition.to_dict())
            net_output = net_output_cond + guidance * (net_output_cond - net_output_uncond)
            latent_unscaled = self._reverse_precondition_output(latent, xt=new_xt, sigma=sigma)
            new_output = indicator * latent_unscaled + (1 - indicator) * net_output
            xt = self.scheduler.step(new_output, t, new_xt).prev_sample
            s_next = float(self.scheduler.sigmas[self.scheduler.step_index])   # the noise level of the new sample
            m = full if s_next >= clear_sigma else (record["cells"] if s_next >= pin_sigma else None)
            if m is not None:
                held = (G + s_next * z).to(xt.dtype); xt = torch.where(m.to(xt.dtype) > 0.5, held, xt)
                record["held"].append({"step": k + 1, "sigma_next": round(s_next, 4), "region": "whole frame" if m is full else "object cells"})
        return xt

    Gen3cPipeline._run_tokenizer_encoding = encoding
    DiffusionV2WModel.generate_samples_from_batch = generate_samples_from_batch


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], add_help=False, allow_abbrev=False)
    ap.add_argument("--guide", default=""); ap.add_argument("--clear_sigma", type=float, default=2.44)
    ap.add_argument("--pin_sigma", type=float, default=0.833); ap.add_argument("--pin_min", type=float, default=0.5)
    ours, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    sys.argv = [sys.argv[0]] + rest
    if not ours.guide:   # scene pass / first pass: GEN3C's script exactly as released
        runpy.run_module(GEN3C_SCRIPT, run_name="__main__")
        return
    from cosmos_predict1.diffusion.inference import gen3c_multiview_points as G3
    record = {"held": []}
    install_guide(ours.guide, ours.clear_sigma, ours.pin_sigma, ours.pin_min, record)
    args = G3.parse_arguments()
    if args.prompt is None:
        args.prompt = ""
    args.disable_guardrail = True; args.disable_prompt_upsampler = True
    G3.demo(args)
    json.dump(dict(guide=ours.guide, clear_sigma=ours.clear_sigma, pin_sigma=ours.pin_sigma, pin_min=ours.pin_min, held=record["held"]),
              open(os.path.join(args.video_save_folder, args.video_save_name + "_guide.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
