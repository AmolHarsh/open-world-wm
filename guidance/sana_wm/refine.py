"""SANA-WM step 6: SANA-WM's LTX-2 refiner on a saved stage-1 latent, unchanged (as for the unguided videos).

SANA-WM's own refine path (`SanaWMPipeline._refine`): 3 distilled Euler steps from sigma 0.909 (0.909 -> 0.725 ->
0.422 -> 0) with the full caption, the video's seed and the input frame as the clean sink, decoded by SANA-WM's VAE;
the sink frame is dropped, so the video has 480 frames.

Inputs:  --latent <name>_latent.pt with its <name>_latent.json beside it (generate.py)
Outputs: <out>/<name>_refined_generated.mp4
Command line:
  python -m guidance.sana_wm.refine --sana_root Sana --latent work/<video>/guided_latent.pt --out work/<video>
Needs one GPU with about 60 GB for 481 frames.
"""
import argparse
import json
from pathlib import Path

from guidance.sana_wm.generate import load_sana


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sana_root", required=True)
    ap.add_argument("--latent", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    M = load_sana(a.sana_root)
    import torch
    lp = Path(a.latent)
    man = json.loads(lp.with_suffix(".json").read_text())
    out = Path(a.out or lp.parent)
    out.mkdir(parents=True, exist_ok=True)
    logger = M.get_root_logger()
    device = torch.device("cuda")
    z = torch.load(lp, map_location="cpu")
    config = M.pyrallis.parse(config_class=M.InferenceConfig, config_path=M.resolve_hf_path(M.HF_DEFAULTS["config"]), args=[])
    rs = M.RefinerSettings(root=M.HF_DEFAULTS["refiner_root"], gemma_root=M.HF_DEFAULTS["refiner_gemma_root"],
                           sink_size=int(man.get("sink_size", 1)), seed=int(man["seed"]))
    pipe = M.SanaWMPipeline(config=config, model_path=M.resolve_hf_path(M.HF_DEFAULTS["model_path"]), device=device,
                            refiner=rs, offload_vae=True, offload_refiner=True, logger=logger)
    params = M.GenerationParams(num_frames=int(man["num_frames"]), fps=int(man["fps"]), step=60, cfg_scale=5.0,
                                flow_shift=None, seed=int(man["seed"]), negative_prompt=None, sampling_algo="flow_euler_ltx")
    if getattr(pipe, "vae", None) is None:
        pipe._build_vae()
    with torch.inference_mode():        # SANA-WM's generate() runs under inference mode; _refine called directly needs it too
        video = pipe._refine(z.to(device), man["prompt"], params, rs)
    M.write_video(out, f"{man['name']}_refined", video, params.fps, logger)
    print(f"{man['name']}: refined {video.shape}")


if __name__ == "__main__":
    main()
