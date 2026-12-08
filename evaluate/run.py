"""Evaluate generated orbit videos in one command: camera turn -> graded views -> RVF and EVF -> scores.

    python -m evaluate.run --video clip.mp4 --object OOD_Truck --model GEN3C --seed 1 --out results/eval
    python -m evaluate.run --videos videos.csv --out results/eval
    python -m evaluate.run --views views.csv --out results/eval --compare results/scores.csv

For each video, the command
  1. measures the camera turn with Pi3X (camera.py),
  2. cuts the views at 45, 90, 135 and 180 degrees, each at the first frame at which the camera reaches the angle (frames.py),
  3. grades each view with RVF against its reference view, and with EVF against its expectation and the background description (judge.py),
  4. writes one row per view to OUT/scores.csv, with the columns of the released results/scores.csv.

--videos is a CSV with the columns video, object, model and seed, and optionally guidance (none or 3d), commanded, frames and never.
--views grades views that are already cut, such as the released graded frames. It is a CSV with the columns views, object, model and
seed, and optionally guidance. Each views folder holds az045.png ... az180.png; a missing file is a view the camera never reached.
Relative paths in either CSV are read from the CSV's own folder.

A view the camera never reaches scores 0. The command lists these views, to be checked by eye before grading (--steps camera,views):
- if the estimator failed, as in space and sky scenes, take the frame at which the commanded trajectory reaches the angle
  (--commanded 135 180, or the CSV column commanded "135 180");
- a clearly wrong estimate is corrected by giving the frame (--frame 90=31, or the column frames "90=31"), or by marking the view as
  never reached (--never 180, or the column never "180").

The benchmark folder holds objects.json ({object: "familiar" or "unfamiliar"}), expectations.json ({object: {angle: text}}),
backgrounds.json ({object: {PLACE, GROUND, LIGHT, WEATHER}}) and references/<object>/az045.png ... az180.png (or .jpg).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

from . import frames as FR

TARGETS = FR.TARGETS
COLUMNS = ["guidance", "model", "seed", "object", "group", "angle", "reached", "rvf", "evf_object", "evf_background"]
MAX = {"rvf": 16, "evf_object": 8, "evf_background": 8}
# The generated view inside each model's output video, and the stride of the frames given to the camera probe.
MODELS = {
    "GEN3C": {"crop": "last_1280", "stride": 1},
    "Uni3C": {"crop": None, "stride": 1},
    "RealCam-I2V": {"crop": None, "stride": 1},
    "SANA-WM": {"crop": None, "stride": 6},
    "SolarWM": {"crop": None, "stride": 1},
}


# ---------------------------------------------------------------- inputs
def angles(text):
    return [int(x) for x in str(text or "").replace(",", " ").split()]


def frame_fixes(text):
    out = {}
    for item in str(text or "").replace(",", " ").split():
        a, f = item.split("=")
        out[int(a)] = int(f)
    return out


def load_jobs(a):
    rows = []
    if a.video or a.views_dir:
        rows.append({"video": a.video, "views": a.views_dir, "object": a.object, "model": a.model, "seed": a.seed,
                     "guidance": a.guidance, "commanded": " ".join(map(str, a.commanded or [])), "frames": " ".join(a.frame or []),
                     "never": " ".join(map(str, a.never or []))})
    for path in (a.videos, a.views):
        if path:
            base = os.path.dirname(os.path.abspath(path))       # relative paths in the CSV are relative to its folder
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    for k in ("video", "views"):
                        if r.get(k) and not os.path.isabs(r[k]):
                            r[k] = os.path.join(base, r[k])
                    rows.append(r)
    jobs = []
    for r in rows:
        if not r.get("object") or not r.get("model") or r.get("seed") in (None, ""):
            raise SystemExit(f"each video needs object, model and seed: {r}")
        jobs.append({"video": r.get("video") or None, "views": r.get("views") or None, "object": r["object"], "model": r["model"],
                     "seed": int(r["seed"]), "guidance": r.get("guidance") or "none", "commanded": angles(r.get("commanded")),
                     "frames": frame_fixes(r.get("frames")), "never": angles(r.get("never"))})
    if not jobs:
        raise SystemExit("give --video (or --views_dir) with --object, --model and --seed, or a --videos / --views CSV")
    return jobs


def load_benchmark(root):
    def read(name):
        with open(os.path.join(root, name)) as f:
            return json.load(f)
    return read("objects.json"), read("expectations.json"), read("backgrounds.json")


def reference(root, obj, angle):
    for ext in ("png", "jpg"):
        p = os.path.join(root, "references", obj, "az%03d.%s" % (angle, ext))
        if os.path.exists(p):
            return p
    raise SystemExit(f"no reference view for {obj} at {angle} deg in {root}/references")


def work_dir(out, job):
    return os.path.join(out, job["guidance"], job["model"], "s%d" % job["seed"], job["object"])


def settings(job, a):
    preset = MODELS.get(job["model"], {})
    crop = a.crop if a.crop is not None else preset.get("crop")
    stride = a.stride if a.stride is not None else preset.get("stride", 1)
    return (None if crop == "none" else crop), stride


# ---------------------------------------------------------------- steps 1 and 2
def run_camera(jobs, a):
    todo = [j for j in jobs if j["video"] and (a.redo or not os.path.exists(os.path.join(work_dir(a.out, j), "probe.json")))]
    if not todo:
        return
    from . import camera
    est = camera.load_estimator()
    for j in todo:
        crop, stride = settings(j, a)
        out = camera.probe(j["video"], stride=stride, crop=crop, model=est)
        d = work_dir(a.out, j)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "probe.json"), "w") as f:
            json.dump(out, f, indent=1)
        print(f"[camera] {j['model']} s{j['seed']} {j['object']}: final turn {out['final_turn_deg']:.1f} deg", flush=True)
    del est
    import torch
    torch.cuda.empty_cache()


def run_views(jobs, a):
    unreached = []
    for j in jobs:
        if not j["video"]:
            continue
        d = work_dir(a.out, j)
        if not os.path.exists(os.path.join(d, "probe.json")):
            raise SystemExit(f"no camera probe for {j['video']}: run the camera step first")
        with open(os.path.join(d, "probe.json")) as f:
            pr = json.load(f)
        n = pr["n_frames"]
        measured = FR.measured_frames(pr["yaw_curve"], n)
        cmd = FR.commanded_frames(n)
        frames, turned, how = {}, {}, {}
        for t in TARGETS:
            if t in j["never"]:
                continue
            if t in j["frames"]:
                frames[t], how[t] = j["frames"][t], "given"
            elif t in j["commanded"]:
                frames[t], how[t] = cmd[t], "commanded"
            elif t in measured:
                frames[t], turned[t] = measured[t]
                how[t] = "measured"
        crop, _ = settings(j, a)
        info = FR.cut_views(j["video"], d, frames=frames, crop=crop, measured=turned, sources=how)
        for t in info["not_reached"]:
            if t not in j["never"]:
                unreached.append((j, t))
    if unreached:
        print("[views] views the camera did not reach, to be checked by eye (score 0 unless corrected):")
        for j, t in unreached:
            print(f"    {j['model']} s{j['seed']} {j['object']} {t} deg  ({work_dir(a.out, j)})")


# ---------------------------------------------------------------- step 3
def view_files(j, a):
    d = j["views"] or work_dir(a.out, j)
    return {t: os.path.join(d, "az%03d.png" % t) for t in TARGETS if os.path.exists(os.path.join(d, "az%03d.png" % t))}


def run_judge(jobs, a):
    from .judge import Judge
    groups, expectations, backgrounds = load_benchmark(a.benchmark)
    judge = None
    rows = []
    for j in jobs:
        d = work_dir(a.out, j)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "answers.json")
        answers = {}
        if os.path.exists(path) and not a.redo:
            with open(path) as f:
                answers = json.load(f)
        views = view_files(j, a)
        for t in TARGETS:
            row = {"guidance": j["guidance"], "model": j["model"], "seed": j["seed"], "object": j["object"],
                   "group": groups[j["object"]], "angle": t}
            if t not in views:
                rows.append(dict(row, reached="no", rvf=0, evf_object=0, evf_background=""))
                continue
            calls = {"rvf": lambda: judge.rvf(reference(a.benchmark, j["object"], t), views[t], t),
                     "evf_object": lambda: judge.evf_object(views[t], t, expectations[j["object"]][str(t)]),
                     "evf_background": lambda: judge.evf_background(views[t], t, backgrounds[j["object"]])}
            scores = {}
            for metric, call in calls.items():
                key = "%s_%03d" % (metric, t)
                if key not in answers:
                    judge = judge or Judge()
                    answers[key] = call()
                    with open(path + ".tmp", "w") as f:
                        json.dump(answers, f, indent=1, ensure_ascii=False)
                    os.replace(path + ".tmp", path)
                s = answers[key]["score"]
                scores[metric] = "" if s is None else s
                if s is None:
                    print(f"[judge] no score after the re-ask: {j['model']} s{j['seed']} {j['object']} {t} {metric}", flush=True)
            rows.append(dict(row, reached="yes", **scores))
        print(f"[judge] {j['model']} s{j['seed']} {j['object']}: " + video_line(rows[-4:]), flush=True)
    return rows


def video_line(rows):
    out = []
    for m in ("rvf", "evf_object", "evf_background"):
        v = [r[m] for r in rows if r[m] != ""]
        if m == "evf_background":
            v = [r[m] for r in rows if r["reached"] == "yes" and r[m] != ""]
        out.append(f"{m} {100.0 * np.mean(v) / MAX[m]:.1f}" if v else f"{m} -")
    return ", ".join(out)


# ---------------------------------------------------------------- scores and comparison
def write_scores(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def compare(rows, path):
    """Agreement of the new scores with another scores file, on the views both contain."""
    key = lambda r: (r["guidance"], r["model"], str(r["seed"]), r["object"], str(r["angle"]))
    with open(path, newline="") as f:
        ref = {key(r): r for r in csv.DictReader(f)}
    both = [(r, ref[key(r)]) for r in rows if key(r) in ref]
    print(f"[compare] {len(both)} of {len(rows)} views are in {path}")
    for m in ("rvf", "evf_object", "evf_background"):
        pairs = [(float(r[m]), float(s[m])) for r, s in both if r[m] != "" and s[m] != ""]
        if pairs:
            d = np.array([x - y for x, y in pairs])
            print(f"    {m:15s} {len(pairs)} views: identical {int((d == 0).sum())}, within 1 point {int((np.abs(d) <= 1).sum())}, "
                  f"mean difference {d.mean():+.2f}, mean absolute difference {np.abs(d).mean():.2f}")
    reach = sum(1 for r, s in both if r["reached"] == s["reached"])
    print(f"    reached         same in {reach} of {len(both)} views")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video")
    ap.add_argument("--views_dir")
    ap.add_argument("--object")
    ap.add_argument("--model")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--guidance", default="none")
    ap.add_argument("--commanded", type=int, nargs="*")
    ap.add_argument("--frame", action="append", help="ANGLE=FRAME, a given frame for one angle")
    ap.add_argument("--never", type=int, nargs="*")
    ap.add_argument("--videos", help="CSV of videos")
    ap.add_argument("--views", help="CSV of views already cut")
    ap.add_argument("--benchmark", default="benchmark")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--steps", default="camera,views,judge")
    ap.add_argument("--crop", default=None, help="none, last_1280 or right_half; default from the model name")
    ap.add_argument("--stride", type=int, default=None, help="probe every n-th frame; default from the model name, else 1")
    ap.add_argument("--redo", action="store_true", help="recompute probes and answers that already exist")
    ap.add_argument("--compare", help="a scores file to compare the new scores with")
    a = ap.parse_args(argv)
    jobs = load_jobs(a)
    steps = set(a.steps.split(","))
    os.makedirs(a.out, exist_ok=True)
    if "camera" in steps:
        run_camera(jobs, a)
    if "views" in steps:
        run_views(jobs, a)
    if "judge" in steps:
        rows = run_judge(jobs, a)
        write_scores(rows, os.path.join(a.out, "scores.csv"))
        print(f"[scores] {len(rows)} views -> {os.path.join(a.out, 'scores.csv')}")
        if a.compare:
            compare(rows, a.compare)


if __name__ == "__main__":
    sys.exit(main())
