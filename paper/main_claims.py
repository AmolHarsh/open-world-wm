"""Recompute the paper's main claims from results/scores.csv.

1. The familiarity gap (Sec. 4): familiar objects score higher than unfamiliar ones on both metrics, in each model
   and at each angle. Gap = mean of the 20 familiar objects minus mean of the 20 unfamiliar ones, both seeds
   combined; one-sided bootstrap over objects (200,000 resamples); Cohen's d.
2. 3D guidance narrows the gap (Sec. 5, Table 3): the flagged videos before and after guidance, the gap of each model
   with every flagged video at its new score, two-sided Wilcoxon tests over videos, and the bootstrap test of the drop.

Scores are percentages of each metric's maximum (RVF out of 16, EVF out of 8). A view the camera never reaches scores 0;
a video's score is the mean of its four views.

    python paper/main_claims.py results/scores.csv
"""
import csv
import sys

import numpy as np
from scipy.stats import wilcoxon

MODELS = ["SANA-WM", "SolarWM", "Uni3C", "RealCam-I2V", "GEN3C"]
ANGLES = (45, 90, 135, 180)
MAX = {"rvf": 16, "evf": 8}

rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "results/scores.csv")))
OBJECTS = []
for r in rows:
    if r["object"] not in OBJECTS:
        OBJECTS.append(r["object"])
FAM = [o for o in OBJECTS if o.startswith("ID_")]
UNF = [o for o in OBJECTS if o.startswith("OOD_")]
V = {}
for r in rows:
    V[(r["guidance"], r["model"], int(r["seed"]), r["object"], int(r["angle"]))] = r


def view(m, s, o, a, met, guidance="none"):
    r = V[(guidance, m, s, o, a)]
    return 100 * float(r["rvf" if met == "rvf" else "evf_object"]) / MAX[met]


def reached(m, s, o, a):
    return V[("none", m, s, o, a)]["reached"] == "yes"


PLAIN = {(m, s, o, met): float(np.mean([view(m, s, o, a, met) for a in ANGLES]))
         for m in MODELS for s in (1, 2) for o in OBJECTS for met in ("rvf", "evf")}
GUIDED = sorted({(m, s, o) for (g, m, s, o, a) in V if g == "3d"})
FIX = {(m, s, o): [float(np.mean([view(m, s, o, a, met, "3d") for a in ANGLES])) for met in ("rvf", "evf")] for m, s, o in GUIDED}


def gap_tests():
    rng = np.random.default_rng(20261024)
    nb = 200000

    def boot(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = a[rng.integers(0, len(a), (nb, len(a)))].mean(1) - b[rng.integers(0, len(b), (nb, len(b)))].mean(1)
        sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        return {"fam": a.mean(), "unf": b.mean(), "gap": a.mean() - b.mean(), "p": float((d <= 0).mean()), "d": (a.mean() - b.mean()) / sp}

    R = {}
    for m in MODELS:
        for met in ("rvf", "evf"):
            R[f"{m}|{met}"] = boot([np.mean([PLAIN[(m, s, o, met)] for s in (1, 2)]) for o in FAM],
                                   [np.mean([PLAIN[(m, s, o, met)] for s in (1, 2)]) for o in UNF])
            for s in (1, 2):
                R[f"{m}|{met}|s{s}"] = boot([PLAIN[(m, s, o, met)] for o in FAM], [PLAIN[(m, s, o, met)] for o in UNF])
    pool = lambda o, met: np.mean([PLAIN[(m, s, o, met)] for m in MODELS for s in (1, 2)])
    for met in ("rvf", "evf"):
        R[f"pooled|{met}"] = boot([pool(o, met) for o in FAM], [pool(o, met) for o in UNF])
    R["pooled|both"] = boot([(pool(o, "rvf") + pool(o, "evf")) / 2 for o in FAM], [(pool(o, "rvf") + pool(o, "evf")) / 2 for o in UNF])
    for a in ANGLES:
        for met in ("rvf", "evf"):
            per = lambda o: np.mean([view(m, s, o, a, met) for m in MODELS for s in (1, 2)])
            R[f"angle|{a}|{met}"] = boot([per(o) for o in FAM], [per(o) for o in UNF])
    return R


def interval(a, b, nb=4000000, seed=1, chunk=200000):
    """95% bootstrap interval of a difference of group means, resampling each group's objects."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.concatenate([a[rng.integers(0, len(a), (chunk, len(a)))].mean(1) - b[rng.integers(0, len(b), (chunk, len(b)))].mean(1)
                        for _ in range(nb // chunk)])
    return np.percentile(d, [2.5, 97.5])


def gain_interval(met, nb=4000000, seed=1, chunk=200000):
    """95% interval of the mean guidance gain over the flagged videos, resampling objects with all their videos."""
    i = 0 if met == "rvf" else 1
    per = {}
    for k in GUIDED:
        per.setdefault(k[2], []).append(FIX[k][i] - PLAIN[(k[0], k[1], k[2], met)])
    sums = np.array([np.sum(v) for v in per.values()])
    cnts = np.array([len(v) for v in per.values()])
    rng = np.random.default_rng(seed)
    ms = []
    for _ in range(nb // chunk):
        idx = rng.integers(0, len(sums), (chunk, len(sums)))
        ms.append(sums[idx].sum(1) / cnts[idx].sum(1))
    return sums.sum() / cnts.sum(), np.percentile(np.concatenate(ms), [2.5, 97.5])


def guidance():
    R = {}
    for m in MODELS:
        keys = [k for k in FIX if k[0] == m]
        for i, met in ((0, "rvf"), (1, "evf")):
            p = np.array([PLAIN[(k[0], k[1], k[2], met)] for k in keys])
            f = np.array([FIX[k][i] for k in keys])
            R[f"{m}|{met}|before"], R[f"{m}|{met}|after"], R[f"{m}|{met}|p"] = p.mean(), f.mean(), wilcoxon(p, f).pvalue
            score = lambda o: np.mean([FIX[(m, s, o)][i] if (m, s, o) in FIX else PLAIN[(m, s, o, met)] for s in (1, 2)])
            R[f"{m}|{met}|gap_after"] = np.mean([score(o) for o in FAM]) - np.mean([score(o) for o in UNF])
            sb = lambda o: np.mean([PLAIN[(m, s, o, met)] for s in (1, 2)])
            R[f"{m}|{met}|gap_before"] = np.mean([sb(o) for o in FAM]) - np.mean([sb(o) for o in UNF])
        R[f"{m}|n"] = (sum(k[2] in FAM for k in keys), sum(k[2] in UNF for k in keys))
    for i, met in ((0, "rvf"), (1, "evf")):
        bo = lambda o: np.mean([PLAIN[(m, s, o, met)] for m in MODELS for s in (1, 2)])
        af = lambda o: np.mean([FIX[(m, s, o)][i] if (m, s, o) in FIX else PLAIN[(m, s, o, met)] for m in MODELS for s in (1, 2)])
        fb, ub = np.array([bo(o) for o in FAM]), np.array([bo(o) for o in UNF])
        fa, ua = np.array([af(o) for o in FAM]), np.array([af(o) for o in UNF])
        R[f"all|{met}|before"] = np.mean([PLAIN[(k[0], k[1], k[2], met)] for k in FIX])
        R[f"all|{met}|after"] = np.mean([FIX[k][i] for k in FIX])
        R[f"all|{met}|gap_before"], R[f"all|{met}|gap_after"] = fb.mean() - ub.mean(), fa.mean() - ua.mean()
        R[f"all|{met}|fam_gain"], R[f"all|{met}|unf_gain"] = fa.mean() - fb.mean(), ua.mean() - ub.mean()
        rng = np.random.default_rng(20261111)
        ii, jj = rng.integers(0, 20, (200000, 20)), rng.integers(0, 20, (200000, 20))
        narrow = (fb[ii].mean(1) - ub[jj].mean(1)) - (fa[ii].mean(1) - ua[jj].mean(1))
        R[f"all|{met}|p_narrow"] = float((narrow <= 0).mean())
        R[f"all400|{met}|before"] = np.mean([PLAIN[(m, s, o, met)] for m in MODELS for s in (1, 2) for o in OBJECTS])
        R[f"all400|{met}|after"] = np.mean([FIX[(m, s, o)][i] if (m, s, o) in FIX else PLAIN[(m, s, o, met)]
                                            for m in MODELS for s in (1, 2) for o in OBJECTS])
    return R


def flagged(m, s, o):
    """The failure rule: at least two of the four views score 2 or less of 8 on EVF or are never reached."""
    return sum(1 for a in ANGLES if not reached(m, s, o, a) or float(V[("none", m, s, o, a)]["evf_object"]) <= 2) >= 2


if __name__ == "__main__":
    P = lambda x: "< 0.001" if x < 0.001 else f"{x:.3f}"
    G = gap_tests()
    print("1. THE FAMILIARITY GAP (Sec. 4)")
    for met in ("rvf", "evf"):
        x = G[f"pooled|{met}"]; lo, hi = interval(
            [np.mean([PLAIN[(m, s, o, met)] for m in MODELS for s in (1, 2)]) for o in FAM],
            [np.mean([PLAIN[(m, s, o, met)] for m in MODELS for s in (1, 2)]) for o in UNF])
        print(f"   all five models, {met.upper()}: familiar {x['fam']:.1f} vs unfamiliar {x['unf']:.1f}, gap {x['gap']:.1f} "
              f"(95% interval {lo:.1f} to {hi:.1f}), d = {x['d']:.2f}, p {P(x['p'])}")
    for m in MODELS:
        print(f"   {m:13s} " + " | ".join(f"{met.upper()} gap {G[f'{m}|{met}']['gap']:+5.1f} p {P(G[f'{m}|{met}']['p'])}" for met in ("rvf", "evf")))
    for a in ANGLES:
        print(f"   {a:3d} deg       " + " | ".join(f"{met.upper()} gap {G[f'angle|{a}|{met}']['gap']:+5.1f} p {P(G[f'angle|{a}|{met}']['p'])}" for met in ("rvf", "evf")))
    bg = [(float(r["evf_background"]), float(r["evf_object"])) for r in rows
          if r["guidance"] == "none" and r["reached"] == "yes" and r["evf_background"] != ""]
    print(f"   background vs object on the {len(bg)} reached views: the background is preserved (6 or more of 8) in "
          f"{100 * np.mean([b >= 6 for b, _ in bg]):.0f}% of them, the object in only {100 * np.mean([o >= 6 for _, o in bg]):.0f}%")
    print("\n2. 3D GUIDANCE NARROWS THE GAP (Sec. 5, Table 3)")
    fl = {(m, s, o) for m in MODELS for s in (1, 2) for o in OBJECTS if flagged(m, s, o)}
    print(f"   flagged: {sum(k[2] in UNF for k in fl)} of 200 unfamiliar and {sum(k[2] in FAM for k in fl)} of 200 familiar videos; "
          f"all {len(FIX)} guided videos are the flagged ones: {fl == set(FIX)}")
    R = guidance()
    for m in MODELS:
        nf, nu = R[f"{m}|n"]
        print(f"   {m:13s} {nf} + {nu:2d} | RVF {R[f'{m}|rvf|before']:4.1f} -> {R[f'{m}|rvf|after']:4.1f} | EVF {R[f'{m}|evf|before']:4.1f} -> "
              f"{R[f'{m}|evf|after']:4.1f} | gap RVF {R[f'{m}|rvf|gap_before']:4.1f} -> {R[f'{m}|rvf|gap_after']:4.1f}, EVF "
              f"{R[f'{m}|evf|gap_before']:4.1f} -> {R[f'{m}|evf|gap_after']:4.1f} | Wilcoxon p {R[f'{m}|rvf|p']:.4f} / {R[f'{m}|evf|p']:.4f}")
    for met in ("rvf", "evf"):
        g, (lo, hi) = gain_interval(met)
        print(f"   {met.upper()}: the {len(FIX)} flagged videos {R[f'all|{met}|before']:.1f} -> {R[f'all|{met}|after']:.1f} "
              f"(gain {g:.1f}, 95% interval {lo:.1f} to {hi:.1f}); all 400 videos {R[f'all400|{met}|before']:.1f} -> {R[f'all400|{met}|after']:.1f}; "
              f"gains familiar {R[f'all|{met}|fam_gain']:.1f}, unfamiliar {R[f'all|{met}|unf_gain']:.1f}; "
              f"gap {R[f'all|{met}|gap_before']:.1f} -> {R[f'all|{met}|gap_after']:.1f}, p {P(R[f'all|{met}|p_narrow'])}")
    allr = [k for k in FIX if all(reached(k[0], k[1], k[2], a) for a in ANGLES)]
    other = [(m, 3 - s, o) for m, s, o in FIX]
    print(f"   videos whose camera already reached every view: {len(allr)}, RVF "
          f"{np.mean([PLAIN[(k[0], k[1], k[2], 'rvf')] for k in allr]):.1f} -> {np.mean([FIX[k][0] for k in allr]):.1f}")
    print(f"   the same videos generated with the other seed, without guidance: RVF "
          f"{np.mean([PLAIN[(m, s, o, 'rvf')] for m, s, o in other]):.1f}, EVF {np.mean([PLAIN[(m, s, o, 'evf')] for m, s, o in other]):.1f}")
