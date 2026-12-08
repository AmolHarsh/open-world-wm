"""Stage 5 (GPU): SolarWM generates the guided video, with the guide in its early denoising steps.

This runs SolarWM's released command line (`infer`) unchanged on the one-entry test index of make_entry.py,
so the input image, caption, camera trajectory and noise seed are those of the unguided video. Before the
command line starts, pin.py adds the guide to SolarWM's sampler: the whole guide frame at steps 1 and 2 of
4, the 3D asset also at step 3, and step 4 unguided (defaults of --object-steps and --scene-steps).

Run from the SolarWM repository folder, with SolarWM's `src` and this repository on PYTHONPATH. Everything
after `--` goes to SolarWM's command line:

    PYTHONPATH=src:/path/to/this/repo python -m torch.distributed.run --standalone --nproc-per-node=1 \
        -m guidance.solarwm.run_guided --guide WORK/guide.npz --pin_log WORK/pin_log.json -- infer \
        --config configs/examples/wan22_ti2v_5b/infer_stage2_sgf_camera_length.yaml \
        --set model.base_path=SolarWM-5B-base --set checkpoint.path=SolarWM-5B-sgf-stage2-81f \
        --set data.index_root=RELEASE --set data.transport.root=RELEASE \
        --set data.test_index=recipes/NAME/test-index.jsonl.gz --set validation.sample_count=1 \
        --set inference.run_id=NAME --set runtime.output_dir=WORK/out

The video is written to WORK/out/runs/NAME/generation/model_self_forcing_nfe4/slot-000000/video.mp4.
"""
import argparse
import sys

from guidance.solarwm import pin


def steps(s):
    return [float(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--guide", required=True, help="guide.npz (comp, obj, clear)")
    ap.add_argument("--object-steps", type=steps, default=[1.0, 1.0, 1.0, 0.0], help="weight of the object cells at steps 1-4")
    ap.add_argument("--scene-steps", type=steps, default=[1.0, 1.0, 0.0, 0.0], help="weight of the other cells at steps 1-4")
    ap.add_argument("--threshold", type=float, default=0.5, help="share of a latent cell the object must cover")
    # not "--log": torch.distributed.run reads an abbreviated --log as its own --log-dir and stops
    ap.add_argument("--pin_log", help="JSON log of the pinned latent cells")
    ours, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    pin.configure(ours.guide, ours.object_steps, ours.scene_steps, ours.threshold, ours.pin_log)
    pin.patch_sampler()
    from solarwm.cli import main as solarwm_main
    sys.argv = [sys.argv[0]] + rest
    raise SystemExit(solarwm_main())


if __name__ == "__main__":
    main()
