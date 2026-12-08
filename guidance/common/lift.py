"""Lift the input image and the two synthesized views to a 3D asset with TRELLIS.

TRELLIS (TRELLIS-image-large) runs in its multi-image mode on the three object crops of
guidance.common.prepare_views, each with its mask as the alpha channel: seed 1, 12 sampling steps with
guidance strength 7.5 for the sparse structure and 12 steps with strength 3 for the structured latent.
The 3D asset is the TRELLIS output in 3D Gaussians, saved as a PLY file.

Inputs:  DIR/{input,090,180}_obj.png and DIR/{input,090,180}_objmask.png.
Outputs: the 3D asset (PLY of 3D Gaussians).
Needs a GPU and the TRELLIS code importable as `trellis` (https://github.com/microsoft/TRELLIS).

    python -m guidance.common.lift --dir OUT_DIR --out OUT_DIR/asset.ply
"""
import argparse
import os

os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")

from PIL import Image  # noqa: E402

MODEL = "JeffreyXiang/TRELLIS-image-large"
SPARSE_STRUCTURE = {"steps": 12, "cfg_strength": 7.5}
STRUCTURED_LATENT = {"steps": 12, "cfg_strength": 3}


def with_alpha(d, view):
    im = Image.open(os.path.join(d, f"{view}_obj.png")).convert("RGB")
    m = Image.open(os.path.join(d, f"{view}_objmask.png")).convert("L").resize(im.size, Image.NEAREST)
    im.putalpha(m)
    return im


def lift(d, out, seed=1):
    from trellis.pipelines import TrellisImageTo3DPipeline
    pipe = TrellisImageTo3DPipeline.from_pretrained(MODEL)
    pipe.cuda()
    result = pipe.run_multi_image([with_alpha(d, v) for v in ("input", "090", "180")], seed=seed,
                                  sparse_structure_sampler_params=SPARSE_STRUCTURE, slat_sampler_params=STRUCTURED_LATENT)
    result["gaussian"][0].save_ply(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", required=True, help="folder written by guidance.common.prepare_views")
    ap.add_argument("--out", required=True, help="output PLY")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    lift(a.dir, a.out, a.seed)


if __name__ == "__main__":
    main()
