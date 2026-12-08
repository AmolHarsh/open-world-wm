"""Familiar and unfamiliar scores and the familiarity gap of each model in a scores file.

    python -m evaluate.gap results/eval/scores.csv
    python -m evaluate.gap results/eval/scores.csv --model MyModel

The scores file is the one evaluate.run writes, with the columns of the released results/scores.csv. Only the videos
without guidance (guidance none) count. For each model, as in Sec. 4 of the paper:
- a video's score is the mean of its four views, and a view the camera never reaches scores 0,
- an object's score is the mean of its videos over all seeds,
- the gap is the mean score of the familiar objects minus that of the unfamiliar ones,
- p is the one-sided bootstrap over objects (200,000 resamples): the share of resampled gaps that are 0 or less.
Scores are percentages of each metric's maximum (RVF out of 16, EVF out of 8).

The familiar objects come from DL3DV, so the gap measures familiarity for a model whose camera-control training data
includes DL3DV.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

ANGLES = (45, 90, 135, 180)
METRICS = (("RVF", "rvf", 16), ("EVF", "evf_object", 8))
RESAMPLES = 200000
SEED = 20261024


def object_scores(rows):
    """Score of each object for one model and metric, and the videos that lack a view or a score."""
    videos = defaultdict(dict)
    for r in rows:
        videos[(r["object"], r["seed"])][int(r["angle"])] = r
    scores, skipped = {}, {}
    for name, column, top in METRICS:
        per_object, skipped[name] = defaultdict(list), []
        for (obj, seed), views in sorted(videos.items()):
            if set(views) != set(ANGLES) or any(views[a][column] == "" for a in ANGLES):
                skipped[name].append(f"{obj} seed {seed}")
                continue
            per_object[obj].append(np.mean([100 * float(views[a][column]) / top for a in ANGLES]))
        scores[name] = {obj: float(np.mean(v)) for obj, v in per_object.items()}
    return len(videos), scores, skipped


def bootstrap_p(familiar, unfamiliar):
    """One-sided bootstrap over objects: the share of resampled gaps that are 0 or less."""
    rng = np.random.default_rng(SEED)
    a, b = np.asarray(familiar), np.asarray(unfamiliar)
    d = a[rng.integers(0, len(a), (RESAMPLES, len(a)))].mean(1) - b[rng.integers(0, len(b), (RESAMPLES, len(b)))].mean(1)
    return float((d <= 0).mean())


def main(argv=None):
    p = argparse.ArgumentParser(description="Familiar and unfamiliar scores and the familiarity gap of each model.")
    p.add_argument("scores", nargs="?", default="results/eval/scores.csv", help="scores file written by evaluate.run")
    p.add_argument("--model", action="append", help="only this model (repeat for more); by default every model in the file")
    a = p.parse_args(argv)
    if not os.path.isfile(a.scores):
        sys.exit(f"no scores file at {a.scores}: run evaluate.run first, or give the path")
    with open(a.scores, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["guidance"] == "none"]
    models = list(dict.fromkeys(r["model"] for r in rows))
    if a.model:
        missing = [m for m in a.model if m not in models]
        if missing:
            sys.exit(f"no videos without guidance in {a.scores} for: {', '.join(missing)}")
        models = a.model
    if not models:
        sys.exit(f"no videos without guidance in {a.scores}")
    group = {r["object"]: r["group"] for r in rows}
    show = lambda x: "< 0.001" if x < 0.001 else f"{x:.3f}"
    print("Scores are percentages of each metric's maximum; p is the one-sided bootstrap over objects.")
    for m in models:
        n, scores, skipped = object_scores([r for r in rows if r["model"] == m])
        print(f"\n{m}: {n} videos")
        for name, _, _ in METRICS:
            fam = [s for o, s in scores[name].items() if group[o] == "familiar"]
            unf = [s for o, s in scores[name].items() if group[o] == "unfamiliar"]
            if not fam or not unf:
                print(f"  {name}  needs scored familiar and unfamiliar objects")
                continue
            gap = np.mean(fam) - np.mean(unf)
            print(f"  {name}  familiar {np.mean(fam):5.1f} ({len(fam)} objects)  unfamiliar {np.mean(unf):5.1f} ({len(unf)} objects)"
                  f"  gap {gap:+5.1f}  p {show(bootstrap_p(fam, unf))}")
            if skipped[name]:
                print(f"        left out, a view or a score is missing: {', '.join(skipped[name])}")


if __name__ == "__main__":
    main()
