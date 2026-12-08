"""The familiarity test: how far an input image is from the camera-control training data of the five models.

DINOv2-L (facebook/dinov2-large, float32) embeds the image: the CLS token of the last layer, L2-normalised. The
image's distance is its mean cosine distance to its 10 nearest rows in a bank of training-frame embeddings, one
frame per training video or scene. The calibration is the same distance for 8,000 bank rows drawn at random
(NumPy generator, seed 0), each with its own row left out. An image counts as unfamiliar when its distance is above
the 95th percentile of the calibration. Its percentile is the share of calibration distances below its distance.

Inputs:  the bank, a .npy array (rows x 1024) of DINOv2-L CLS embeddings of the training frames, in a fixed row
         order (the calibration draw depends on it); the images to test.
Outputs: JSON with the calibration's 50th, 95th and 99th percentiles and, per image, its distance, percentile
         and verdict.

    python benchmark_build/familiarity.py --bank bank.npy --out familiarity.json IMAGE [IMAGE ...]
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

K = 10                 # nearest neighbours
N_CALIBRATION = 8000   # bank rows in the calibration
CHUNK = 100_000        # bank rows per distance block
BATCH = 500            # calibration rows per batch
EMBEDDER = "facebook/dinov2-large"


def normalise(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def embed(paths):
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(EMBEDDER)
    net = AutoModel.from_pretrained(EMBEDDER).eval()
    out = []
    with torch.no_grad():
        for p in paths:
            px = proc(images=[Image.open(p).convert("RGB")], return_tensors="pt")["pixel_values"]
            out.append(net(pixel_values=px).last_hidden_state[:, 0].numpy())
    return normalise(np.concatenate(out).astype(np.float32))


def knn_distance(Q, B, self_idx=None, k=K):
    """Mean cosine distance of each row of Q to its k nearest rows of B; self_idx[i] is a row of B left out for Q[i]."""
    q = torch.from_numpy(Q)
    best = torch.full((len(Q), k), float("inf"))
    for s in range(0, len(B), CHUNK):
        D = 1.0 - q @ B[s:s + CHUNK].T
        if self_idx is not None:
            j = self_idx - s
            ok = (j >= 0) & (j < D.shape[1])
            if ok.any():
                D[torch.from_numpy(np.where(ok)[0]), torch.from_numpy(j[ok])] = float("inf")
        best = torch.cat([best, D], 1).topk(k, dim=1, largest=False).values
    return best.mean(1).numpy()


def calibration(V, B):
    pick = np.random.default_rng(0).choice(np.arange(len(V)), size=min(N_CALIBRATION, len(V)), replace=False)
    return np.concatenate([knn_distance(V[pick[s:s + BATCH]], B, self_idx=pick[s:s + BATCH]) for s in range(0, len(pick), BATCH)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bank", required=True, help=".npy array of training-frame embeddings (rows x 1024)")
    ap.add_argument("--out", required=True, help="output JSON")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    V = normalise(np.load(a.bank).astype(np.float32))
    B = torch.from_numpy(V)
    cal = calibration(V, B)
    p95 = float(np.percentile(cal, 95))
    d = knn_distance(embed(a.images), B)
    res = {"bank_rows": int(len(V)), "k": K,
           "calibration": {"n": int(len(cal)), "p50": float(np.percentile(cal, 50)), "p95": p95, "p99": float(np.percentile(cal, 99))},
           "images": {os.path.basename(p): {"distance": float(x), "percentile": float(100 * (cal < x).mean()), "unfamiliar": bool(x > p95)}
                      for p, x in zip(a.images, d)}}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
