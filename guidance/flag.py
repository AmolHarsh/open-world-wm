"""Failure detection: which videos receive 3D guidance.

A video is flagged when at least two of its four views (45, 90, 135 and 180 degrees)
either score 2 or less out of 8 on EVF (the object call) or are never reached by the camera.
Only EVF and the camera are used, so a flagged video can be found without any reference view.

Usage:
    python -m guidance.flag results/scores.csv          # the flagged videos among the unguided ones
    python -m guidance.flag --views views.json          # one new video

`views.json` holds one entry per angle, for example
    {"45": {"reached": true, "evf_object": 5}, "90": {"reached": true, "evf_object": 1}, ...}
"""
import argparse
import csv
import json
from collections import defaultdict

ANGLES = (45, 90, 135, 180)
EVF_FAIL = 2      # a view fails when its EVF object score is at most this (out of 8)
MIN_FAILED = 2    # a video is flagged when at least this many of its views fail


def view_failed(reached, evf_object):
    """A view fails when the camera never reaches it or its EVF object score is 2 or less."""
    return (not reached) or float(evf_object) <= EVF_FAIL


def is_flagged(views):
    """`views` maps each of the four angles to (reached, evf_object)."""
    missing = [a for a in ANGLES if a not in views]
    if missing:
        raise ValueError(f"missing views at {missing} degrees")
    return sum(view_failed(*views[a]) for a in ANGLES) >= MIN_FAILED


def flagged_from_scores(path):
    """The flagged videos among the unguided rows of scores.csv, as (model, seed, object)."""
    views = defaultdict(dict)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["guidance"] != "none":
                continue
            views[(r["model"], int(r["seed"]), r["object"])][int(r["angle"])] = (r["reached"] == "yes", r["evf_object"])
    return sorted(k for k, v in views.items() if is_flagged(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scores", nargs="?", help="scores.csv")
    ap.add_argument("--views", help="JSON file with the four views of one video")
    a = ap.parse_args()
    if a.views:
        v = json.load(open(a.views))
        views = {int(k): (bool(x["reached"]), x["evf_object"]) for k, x in v.items()}
        print("flagged" if is_flagged(views) else "not flagged")
    elif a.scores:
        for m, s, o in flagged_from_scores(a.scores):
            print(f"{m}\t{s}\t{o}")
    else:
        ap.error("give scores.csv or --views")


if __name__ == "__main__":
    main()
