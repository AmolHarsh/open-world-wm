"""The guide in SolarWM's sampler: the guide's latents are pinned into x0 in the early denoising steps.

SolarWM's distilled sampler denoises each chunk of 3 latent frames in 4 steps. At each step it predicts the
clean latents x0, writes the input image's latent into latent frame 0, and (except at the last step) adds
noise again for the next step. Right after the input-image line, this module writes the guide's latents
into x0:
  - object cells (the 3D asset covers at least half of a 16 x 16-pixel latent cell, averaged over the four
    frames of the cell) with the weight of `object_steps` at that step;
  - all other cells (the model's own scene without the original object) with the weight of `scene_steps`.
Latent frame 0 (the input image) is never changed. With object_steps 1,1,1,0 and scene_steps 1,1,0,0 the
whole frame is pinned at steps 1 and 2, the object also at step 3, and step 4 is SolarWM's own prediction.

The guide frames are encoded with SolarWM's own VAE when the sampler first needs them. The patch inserts one
call into the source of SolarWM's released sampler at run time; no installed file is changed. The anchor
line is asserted, so a changed sampler stops the run.
"""
import inspect
import json

import numpy as np

ANCHOR = ("                if start == 0:\n"
          "                    x0 = _restore_first(x0, first_latent, start_frame=0)\n")
CALL = "                x0 = _GUIDE_PIN(x0, start, step_index, provider)\n"
_CFG = {}
_STATE = {}


def latent_cell_masks(mask, n_latent, latent_hw, threshold=0.5):
    """Pixel mask (T, H, W) -> latent-cell mask (n_latent, h, w) float32.

    Coverage of each 16 x 16 cell per frame, then the Wan VAE frame grouping (latent 0 = frame 0, latent k =
    frames 4k-3 .. 4k), then coverage >= threshold."""
    T, H, W = mask.shape
    h, w = latent_hw
    cov = mask.reshape(T, h, H // h, w, W // w).mean(axis=(2, 4))
    lat = [cov[0]] + [cov[4 * k - 3: 4 * k + 1].mean(0) for k in range(1, n_latent)]
    return (np.stack(lat) >= threshold).astype(np.float32)


def configure(guide, object_steps=(1.0, 1.0, 1.0, 0.0), scene_steps=(1.0, 1.0, 0.0, 0.0), threshold=0.5, log=None):
    _CFG.update(guide=guide, object_steps=[float(x) for x in object_steps], scene_steps=[float(x) for x in scene_steps],
                threshold=float(threshold), log=log)


def _load(provider, like):
    import torch
    z = np.load(_CFG["guide"])
    obj, clear, comp = z["obj"], z["clear"], z["comp"]
    px = torch.from_numpy(comp).to(like.device).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0 * 2.0 - 1.0   # [1, 3, T, H, W] in -1..1
    vae = getattr(provider, "vae", None) or provider.codec.vae
    with torch.no_grad():
        G = vae.encode(px.to(torch.bfloat16)).to(like.dtype)                                                  # [1, latents, C, h, w]
    n_lat, hw = G.shape[1], tuple(G.shape[-2:])
    thr = _CFG["threshold"]
    M = torch.from_numpy(latent_cell_masks(obj, n_lat, hw, thr)).to(like.device)[None, :, None]
    MC = torch.from_numpy(latent_cell_masks(clear, n_lat, hw, thr)).to(like.device)[None, :, None]
    MC = MC * (1 - M)
    _STATE.update(G=G, M=M, MC=MC)
    if _CFG.get("log"):
        json.dump({"object_steps": _CFG["object_steps"], "scene_steps": _CFG["scene_steps"], "threshold": thr,
                   "object_cells_per_latent": [int(m.sum()) for m in M[0, :, 0].cpu().numpy()],
                   "scene_cells_per_latent": [int(m.sum()) for m in MC[0, :, 0].cpu().numpy()]}, open(_CFG["log"], "w"), indent=1)


def _guide_pin(x0, start, step_index, provider):
    wo = _CFG["object_steps"][step_index] if step_index < len(_CFG["object_steps"]) else 0.0
    ws = _CFG["scene_steps"][step_index] if step_index < len(_CFG["scene_steps"]) else 0.0
    if wo <= 0 and ws <= 0:
        return x0
    if not _STATE:
        _load(provider, x0)
    G, M, MC = _STATE["G"], _STATE["M"], _STATE["MC"]
    n = x0.shape[1]
    g = G[:, start:start + n].to(x0.dtype)
    m = (M[:, start:start + n] * wo + MC[:, start:start + n] * ws).clamp(0, 1).to(x0.dtype)
    if start == 0:
        m = m.clone()
        m[:, 0] = 0                       # latent frame 0 stays the input image
    return m * g + (1 - m) * x0


def patch_sampler():
    import solarwm.backends.wan22.runtime.stage2 as st
    src = inspect.getsource(st._stage2_self_forcing_latents)
    assert src.count(ANCHOR) == 1, "SolarWM sampler changed: anchor line not found"
    src = src.replace(ANCHOR, ANCHOR + CALL, 1)
    st.__dict__["_GUIDE_PIN"] = _guide_pin
    exec(compile(src, st.__file__, "exec"), st.__dict__)
