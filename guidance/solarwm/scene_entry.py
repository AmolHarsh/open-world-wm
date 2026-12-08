"""Stage 1b (CPU, `own_scene` recipe): a SolarWM sample for SolarWM's own scene without the original object.

The new sample is the video's SolarWM sample (make_entry.py) with two changes: its input video shows the input
image with the object erased, cropped exactly as SolarWM's sample crops the input image, and its prompt is the
scene caption (the caption without the object). The camera trajectory, intrinsics and noise seed are unchanged.
SolarWM then generates the scene unguided from this sample (see README.md).

The crop is found by matching the input image, resized to 864 pixels wide, to the first frame of the sample's
input video (mean absolute difference below 6 grey levels).

Inputs: the index root and one-entry test index of make_entry.py, the input image (960 x 540), the input image
with the object erased (960 x 540), the scene caption. Output: a new index root with one shard and the test
index recipes/<name>/test-index.jsonl.gz.

    python -m guidance.solarwm.scene_entry --index-root RELEASE --test-index recipes/NAME/test-index.jsonl.gz \
        --input-image input.png --object-free scenes/OBJECT/object_free.png --caption scenes/OBJECT/scene_caption.txt \
        --out-root SCENE_RELEASE --name SCENE_NAME
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import tarfile
import tempfile

import numpy as np

from guidance.solarwm.make_entry import read_index, write_index

MEMBERS = ("video_member", "camera_member", "intrinsics_member", "manifest_member")
MAX_CROP_ERROR = 6


def first_frame(video_bytes):
    import imageio.v2 as imageio
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "member.mp4")
        open(p, "wb").write(video_bytes)
        return imageio.mimread(p, memtest=False)[0]


def scene_frame(input_image, object_free, v0):
    """The object-free image cropped like the sample's first frame."""
    import cv2
    H, W = v0.shape[:2]
    photo = cv2.cvtColor(cv2.imread(input_image), cv2.COLOR_BGR2RGB)
    clean = cv2.cvtColor(cv2.imread(object_free), cv2.COLOR_BGR2RGB)
    assert photo.shape == clean.shape, (photo.shape, clean.shape)
    s = W / photo.shape[1]
    ph = cv2.resize(photo, (W, int(round(photo.shape[0] * s))), interpolation=cv2.INTER_AREA)
    cl = cv2.resize(clean, (W, ph.shape[0]), interpolation=cv2.INTER_AREA)
    errs = [np.abs(ph[dy:dy + H].astype(int) - v0.astype(int)).mean() for dy in range(ph.shape[0] - H + 1)]
    dy = int(np.argmin(errs))
    assert errs[dy] < MAX_CROP_ERROR, f"cannot match the sample's first frame (best {errs[dy]:.1f} at row {dy})"
    return cl[dy:dy + H], dy


def write_video(path, frame, n_frames, fps):
    import imageio.v2 as imageio
    w = imageio.get_writer(path, fps=fps, codec="libx264", quality=9, macro_block_size=1, pixelformat="yuv420p")
    for _ in range(n_frames):
        w.append_data(frame)
    w.close()


def scene_entry(index_root, test_index, input_image, object_free, caption, out_root, name):
    e = read_index(os.path.join(index_root, test_index))[0]
    with tarfile.open(os.path.join(index_root, e["shard"])) as tf:
        mem = {m: tf.extractfile(e[m]).read() for m in MEMBERS}
    v0 = first_frame(mem["video_member"])
    f0, dy = scene_frame(input_image, object_free, v0)
    man = json.loads(mem["manifest_member"])
    assert isinstance(man["metadata"], dict)
    man["prompt"] = open(caption).read().strip()
    man["metadata"] = dict(man["metadata"], input=os.path.basename(object_free))
    with tempfile.TemporaryDirectory() as d:
        tv = os.path.join(d, "video.mp4")
        write_video(tv, f0, int(e["num_frames"]), e.get("fps", 16))
        mem["video_member"] = open(tv, "rb").read()
    mem["manifest_member"] = json.dumps(man).encode()
    shard = os.path.join(out_root, "raw-wds", name, "shards", f"{name}-{e['key']}.tar")
    assert not os.path.exists(shard), f"{shard} exists"
    os.makedirs(os.path.dirname(shard), exist_ok=True)
    with tarfile.open(shard, "w") as tf:
        for m in MEMBERS:
            ti = tarfile.TarInfo(e[m])
            ti.size = len(mem[m])
            ti.mtime = 0
            tf.addfile(ti, io.BytesIO(mem[m]))
    digest = hashlib.sha256(open(shard, "rb").read()).hexdigest()
    e2 = dict(e, shard=os.path.relpath(shard, out_root), shard_size=os.path.getsize(shard), shard_digest=digest, dataset=name,
              sample_id=f"{name}/{e['key']}", caption=man["prompt"])
    write_index(os.path.join(out_root, "recipes", name, "test-index.jsonl.gz"), [e2])
    return e2, dy


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index-root", required=True)
    ap.add_argument("--test-index", required=True, help="the one-entry test index of make_entry.py")
    ap.add_argument("--input-image", required=True)
    ap.add_argument("--object-free", required=True, help="the input image with the object erased")
    ap.add_argument("--caption", required=True, help="the scene caption")
    ap.add_argument("--out-root", required=True, help="new index root for the scene sample")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    e2, dy = scene_entry(a.index_root, a.test_index, a.input_image, a.object_free, a.caption, a.out_root, a.name)
    print(f"scene sample {e2['sample_id']}: crop row {dy}, noise seed {e2.get('validation_noise_seed')}, test index recipes/{a.name}/test-index.jsonl.gz")


if __name__ == "__main__":
    main()
