"""Uni3C steps 1 and 4: run Uni3C's cam_control.py on a point-cloud render, without a guide (first pass) or with the guide.

Uni3C's own script cam_control.py is run unchanged. With --guide, three of its parts are wrapped before it starts:
  - load_dataset: after the render video is loaded, the guide video is resized to the generation size as Uni3C resizes its
    render (bicubic, clipped to [-1, 1]; the object mask nearest), frame 0 is replaced by the render's frame 0 (the input
    image), and it is encoded with Uni3C's VAE (mode of the latent distribution, normalised by latents_mean / latents_std);
  - the scheduler's corrector and the step callback: the sample is held to the guide, x = (1 - sigma) G + sigma z
    (G = guide latent, z = this run's initial noise), after each step and after UniPC's corrector, on the whole frame for
    the first --clear_frac of the 40 steps (steps 1-20, sigma 1 -> 0.83) and on the object's latent cells until --pin_frac
    (steps 21-30, sigma -> 0.625); steps 31-40 run unguided. A latent cell belongs to the object when at least half of
    its 4x8x8 pixels are object pixels (guide "obj", with Uni3C's padding of 3 frames in front). Latent frame 0 is left
    to the image condition.
The paper's runs used (from the Uni3C repository root):
  cam_control.py --reference_image INPUT.png --render_path RENDER_DIR --output_path OUT.mp4 --prompt "CAPTION"
                 --nframe 81 [--seed 1124]          (default seed 1024)
Command line (with the Uni3C root and this repository on PYTHONPATH, from the Uni3C root):
  python -m guidance.uni3c.run_uni3c --guide work/<video>/guide.npz --clear_frac 0.5 --pin_frac 0.75 -- <cam_control.py arguments>
  python -m guidance.uni3c.run_uni3c -- <cam_control.py arguments>      (first pass)
Needs one GPU.
"""
import argparse
import runpy
import sys

NSTEPS = 40   # the default of Uni3C's pipeline, not changed by cam_control.py


def object_cells(obj, height, width, pin_min):
    """Latent cells of the object at the generation size: the mask is resized (nearest), padded with 3 empty frames in front
    as Uni3C pads its video, and pooled over 4x8x8 pixels; 1 where at least pin_min of a cell is object; latent frame 0 is 0.
    obj (F, H, W) bool -> (1, 1, F_latent, height / 8, width / 8) float."""
    import torch
    import torch.nn.functional as F
    ob = F.interpolate(torch.from_numpy(obj).float()[:, None], size=(height, width), mode="nearest")[:, 0]
    ob = F.pad(ob[None, None], (0, 0, 0, 0, 3, 0), value=0.0)                                        # 84 frames -> 21 latent frames
    mo = (F.avg_pool3d(ob, kernel_size=(4, 8, 8), stride=(4, 8, 8)) >= pin_min - 1e-6).float(); mo[:, :, 0] = 0
    return mo


def install_guide(guide_path, clear_frac, pin_frac, pin_min):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import src.dataset as ds
    from src.pipelines.pipeline_pcd import PCDControllerPipeline

    KC, KP = int(round(clear_frac * NSTEPS)), int(round(pin_frac * NSTEPS))
    assert 0 <= KC <= KP <= NSTEPS
    st = {}
    orig_load = ds.load_dataset

    def load_dataset(*args, **kw):
        out = orig_load(*args, **kw)
        image, render_video, render_mask, camera_embedding, height, width = out
        pipe, device = kw["pipe"], kw["device"]
        gz = np.load(guide_path)
        comp = torch.from_numpy(gz["comp"]).float() / 127.5 - 1.0                                   # [F,H,W,3] in [-1,1]
        assert comp.shape[0] == kw["nframe"], (comp.shape, kw["nframe"])
        comp = torch.clip(F.interpolate(comp.permute(0, 3, 1, 2), size=(height, width), mode="bicubic"), -1, 1)   # [F,3,h,w]
        gv = comp.permute(1, 0, 2, 3)[None].contiguous()                                             # [1,3,F,h,w]
        gv[:, :, 0] = render_video[:, :, 0].float().cpu()                                            # frame 0 = the input image
        pipe.vae.to(device)
        with torch.no_grad():
            G = pipe.vae.encode(gv.to(device, torch.float32)).latent_dist.mode()
        lm = torch.tensor(pipe.vae.config.latents_mean).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(G.device, G.dtype)
        ls = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(G.device, G.dtype)
        st["G"] = ((G - lm) * ls).float(); pipe.vae.to("cpu"); torch.cuda.empty_cache()
        mo = object_cells(gz["obj"], height, width, pin_min)
        mf = torch.ones_like(mo); mf[:, :, 0] = 0
        st["mobj"], st["mfull"] = mo.to(device), mf.to(device)

        prepare = pipe.prepare_latents

        def prepare_and_keep_noise(*a, **k):
            lat, cond = prepare(*a, **k)
            st["z"] = lat.detach().clone()
            return lat, cond
        pipe.prepare_latents = prepare_and_keep_noise
        sch = pipe.scheduler

        def hold(x, idx):
            if idx < 1 or idx > KP:
                return x
            s_ = sch.sigmas[idx].to(device=x.device, dtype=torch.float32)
            m = (st["mfull"] if idx <= KC else st["mobj"]).to(x.device, torch.float32)
            tgt = (1 - s_) * st["G"].to(x.device) + s_ * st["z"].to(x.device, torch.float32)
            return (m * tgt + (1 - m) * x.float()).to(x.dtype)
        corrector = sch.multistep_uni_c_bh_update
        sch.multistep_uni_c_bh_update = lambda *a, **k: hold(corrector(*a, **k), sch.step_index)
        st["callback"] = lambda p, i, t, kw_: {"latents": hold(kw_["latents"], i + 1)}
        return out

    ds.load_dataset = load_dataset
    orig_call = PCDControllerPipeline.__call__

    def call(self, *a, **k):
        assert k.get("callback_on_step_end") is None, "cam_control.py already sets a step callback"
        k["callback_on_step_end"] = st["callback"]; k["callback_on_step_end_tensor_inputs"] = ["latents"]
        return orig_call(self, *a, **k)
    PCDControllerPipeline.__call__ = call


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], add_help=False, allow_abbrev=False)
    ap.add_argument("--uni3c_script", default="cam_control.py"); ap.add_argument("--guide", default="")
    ap.add_argument("--clear_frac", type=float, default=0.5); ap.add_argument("--pin_frac", type=float, default=0.75)
    ap.add_argument("--pin_min", type=float, default=0.5)
    ours, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    if ours.guide:
        install_guide(ours.guide, ours.clear_frac, ours.pin_frac, ours.pin_min)
    sys.argv = [ours.uni3c_script] + rest
    runpy.run_path(ours.uni3c_script, run_name="__main__")


if __name__ == "__main__":
    main()
