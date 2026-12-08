"""Stage 1 (CPU): the SolarWM test entry of the guided video, and its camera files.

The guided video uses the same SolarWM sample as the unguided video of the flagged pair: the same input
image, caption, camera trajectory and noise seed. This stage copies that sample's entry from the test index of
the unguided run into a one-entry test index inside the same index root, and extracts the sample's camera
path (`camera.npz`, camera-to-world matrices `c2w`), intrinsics (`intrinsics.npy`) and manifest from its shard.

Inputs: the index root of the unguided SolarWM run, its test index, and the sample key (`s5_<object>`).
Outputs: <index root>/recipes/<name>/test-index.jsonl.gz, and camera.npz, intrinsics.npy, manifest.json in --out.

    python -m guidance.solarwm.make_entry --index-root RELEASE --test-index recipes/SET/test-index.jsonl.gz \
        --key s5_ID_lion_bronze --name guided_ID_lion_bronze_s2 --out WORK [--noise-seed 1611027685]
"""
import argparse
import gzip
import json
import os
import tarfile

MEMBERS = {"camera_member": "camera.npz", "intrinsics_member": "intrinsics.npy", "manifest_member": "manifest.json"}


def read_index(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def noise_seed(entry):
    return entry.get("validation_noise_seed", entry.get("noise_seed"))


def find_entry(index_root, test_index, key):
    return next(e for e in read_index(os.path.join(index_root, test_index)) if e["key"] == key)


def extract_camera(index_root, entry, out_dir):
    """Write the sample's camera path, intrinsics and manifest, byte for byte as stored in its shard."""
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(os.path.join(index_root, entry["shard"])) as tf:
        for member, local in MEMBERS.items():
            with open(os.path.join(out_dir, local), "wb") as f:
                f.write(tf.extractfile(entry[member]).read())


def write_index(path, entries):
    """A test index: one JSON line per entry, gzip-compressed."""
    if os.path.exists(path):
        assert read_index(path) == entries, f"{path} holds different entries"
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index-root", required=True, help="index root of the unguided SolarWM run")
    ap.add_argument("--test-index", required=True, help="its test index, relative to the index root")
    ap.add_argument("--key", required=True, help="sample key, s5_<object>")
    ap.add_argument("--name", required=True, help="name of the one-entry test index (also used as the run id)")
    ap.add_argument("--out", required=True, help="work folder for camera.npz, intrinsics.npy, manifest.json")
    ap.add_argument("--noise-seed", type=int, help="the expected noise seed of the sample (checked)")
    a = ap.parse_args()
    entry = find_entry(a.index_root, a.test_index, a.key)
    if a.noise_seed is not None:
        assert int(noise_seed(entry)) == a.noise_seed, (noise_seed(entry), a.noise_seed)
    extract_camera(a.index_root, entry, a.out)
    write_index(os.path.join(a.index_root, "recipes", a.name, "test-index.jsonl.gz"), [entry])
    print(f"{a.key}: noise seed {noise_seed(entry)}, test index recipes/{a.name}/test-index.jsonl.gz")


if __name__ == "__main__":
    main()
