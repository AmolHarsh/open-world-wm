"""Unguided SolarWM video: the input image and caption with the 81-pose orbit of generate/trajectory.py.

SolarWM reads its inputs from a test index, so the input becomes a one-row index in SolarWM's own data format:
the input image resized and centre-cropped to 864 x 480 (Lanczos), repeated as an 81-frame 16 fps clip (SolarWM
takes its first frame), the 81 camera-to-world poses, per-frame intrinsics, the caption, and the object's noise
seed (solarwm_seeds.json; the second seed adds 100). Then SolarWM's released command line runs unchanged:
the distilled stage-2 model (SolarWM-5B-sgf-stage2-81f) on SolarWM-5B-base, with the released config
configs/examples/wan22_ti2v_5b/infer_stage2_sgf_camera_length.yaml (4 steps).

Inputs:  the input image, the caption file, the poses (python -m generate.trajectory --model solarwm) and the seed.
Outputs: OUT_DIR/<name>.mp4 (81 frames, 16 fps, 864 x 480) and SolarWM's own run folder under OUT_DIR/run.

    python -m generate.solarwm --solarwm SOLARWM_DIR --base SolarWM-5B-base --checkpoint SolarWM-5B-sgf-stage2-81f \
        --image INPUT.png --caption CAPTION.txt --poses orbit81.npy --name OBJECT_ID --seed SEED --out-dir OUT_DIR
"""
import argparse
import glob
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

import imageio.v3 as iio
import numpy as np
from PIL import Image

W, H, FPS = 864, 480, 16.0
FOCAL = 969.6969696969696          # written as fx = FOCAL / (2 W), fy = FOCAL / (2 H), cx = cy = 0.5
CONFIG = "configs/examples/wan22_ti2v_5b/infer_stage2_sgf_camera_length.yaml"
RECIPE = "orbit"


def conditioning_clip(image, n):
    s = max(W / image.width, H / image.height)
    im = image.resize((round(image.width * s), round(image.height * s)), Image.LANCZOS)
    left, top = (im.width - W) // 2, (im.height - H) // 2
    im = im.crop((left, top, left + W, top + H))
    buf = io.BytesIO()
    iio.imwrite(buf, np.repeat(np.asarray(im)[None], n, axis=0), extension=".mp4", fps=int(FPS))
    return buf.getvalue()


def write_index(root, key, image, caption, c2w, seed):
    """One shard and one test-index row in SolarWM's sample format."""
    n = len(c2w)
    intr = np.tile(np.array([FOCAL / (W * 2), FOCAL / (H * 2), 0.5, 0.5], dtype=np.float32), (n, 1))
    bi = io.BytesIO(); np.save(bi, intr)
    bc = io.BytesIO(); np.savez(bc, c2w=c2w)
    man = {"key": key, "dataset": RECIPE, "clip_id": key, "video": {"num_frames": n, "fps": FPS, "width": W, "height": H},
           "camera": {"array_key": "c2w", "shape": list(c2w.shape), "dtype": "float32", "convention": "authoritative_source_c2w_no_axis_flip",
                      "finite": True, "magnitude_audit_seconds": 10.0, "max_camera_abs": 20.0, "max_rel_translation": 20.0},
           "prompt": caption, "metadata": {"source": "orbit benchmark", "key": key}}
    os.makedirs(f"{root}/raw-wds/{RECIPE}/shards", exist_ok=True)
    os.makedirs(f"{root}/recipes/{RECIPE}", exist_ok=True)
    shard = f"raw-wds/{RECIPE}/shards/{RECIPE}-000000.tar"
    with tarfile.open(f"{root}/{shard}", "w") as tf:
        for ext, d in ((".video.mp4", conditioning_clip(image, n)), (".camera.npz", bc.getvalue()), (".intrinsics.npy", bi.getvalue()),
                       (".manifest.json", json.dumps(man, indent=1).encode())):
            ti = tarfile.TarInfo(key + ext); ti.size = len(d); ti.mtime = int(time.time()); tf.addfile(ti, io.BytesIO(d))
    raw = open(f"{root}/{shard}", "rb").read()
    row = {"key": key, "clip_id": key, "dataset": RECIPE, "sample_id": f"{RECIPE}/{key}", "caption": caption, "shard": shard,
           "video_member": key + ".video.mp4", "camera_member": key + ".camera.npz", "intrinsics_member": key + ".intrinsics.npy",
           "manifest_member": key + ".manifest.json", "num_frames": n, "fps": FPS, "width": W, "height": H, "kept": True,
           "kept_tier": "xhigh", "partition": "kept-xhigh", "recipe_role": "test", "camera_finite": True, "epoch_repeats": 1,
           "reject_reasons": [], "frame_bucket": "81-152", "shard_size": len(raw), "shard_digest": hashlib.sha256(raw).hexdigest(),
           "validation_noise_seed": seed}
    with gzip.open(f"{root}/recipes/{RECIPE}/test-index.jsonl.gz", "wt") as f:
        f.write(json.dumps(row) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--solarwm", required=True, help="the SolarWM checkout")
    ap.add_argument("--base", required=True, help="SolarWM-5B-base weights")
    ap.add_argument("--checkpoint", required=True, help="SolarWM-5B-sgf-stage2-81f weights")
    ap.add_argument("--image", required=True)
    ap.add_argument("--caption", required=True)
    ap.add_argument("--poses", required=True, help="(81, 4, 4) camera-to-world .npy from generate.trajectory")
    ap.add_argument("--name", required=True, help="object ID, also the output file name")
    ap.add_argument("--seed", type=int, required=True, help="the object's noise seed (solarwm_seeds.json)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out_dir)
    root, run = os.path.join(out, "index"), os.path.join(out, "run")
    write_index(root, a.name, Image.open(a.image).convert("RGB"), open(a.caption).read().strip(),
                np.load(a.poses).astype(np.float32), a.seed)
    sets = {"model.base_path": os.path.abspath(a.base), "checkpoint.path": os.path.abspath(a.checkpoint), "data.index_root": root,
            "data.transport.root": root, "data.test_index": f"recipes/{RECIPE}/test-index.jsonl.gz", "validation.sample_count": 1,
            "inference.run_id": RECIPE, "runtime.output_dir": run}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1", "-m", "solarwm", "infer", "--config", CONFIG]
    for k, v in sets.items():
        cmd += ["--set", f"{k}={v}"]
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.abspath(a.solarwm), "src"))
    subprocess.run(cmd, cwd=a.solarwm, env=env, check=True)
    video = glob.glob(f"{run}/runs/{RECIPE}/generation/*/slot-*/video.mp4")
    assert len(video) == 1, video
    shutil.copy(video[0], os.path.join(out, f"{a.name}.mp4"))


if __name__ == "__main__":
    main()
