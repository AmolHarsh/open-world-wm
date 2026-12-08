"""Stage 4. The model's own scene without the original object: four quarter turns made by RealCam-I2V itself.

Each quarter is one RealCam-I2V run (81 frames, 50 steps, the object's scene seed) with the scene caption (the scene
without the object) and RealCam-I2V's own scene preview of its start image held while t >= 800 (the first 10 of the
50 denoising steps). The hold mask is strict: a preview pixel counts as empty when every channel is >= 245, frame 0 is
held whole, and RealCam-I2V's own 5 x 5 erosion follows (videos.json can give RealCam-I2V's default rule for a quarter).
  c1: from the input image with the object erased, quarter turn to the right (0 -> +90 degrees)
  b1: from the input image with the object erased, quarter turn to the left  (0 -> -90 degrees)
  c2: from the last frame of c1, a further quarter turn to the right (+90 -> +180)
  b2: from the last frame of b1, a further quarter turn to the left  (-90 -> -180)
The camera files come from stage 3. Every RealCam-I2V call and every preview runs in its own process.

Inputs:  <work>/<object>/input_erased.png, cameras/quarter_right.txt, cameras/quarter_left.txt, <assets>/<scene_caption>
Outputs: <work>/<object>/scene/{c1,b1,c2,b2}.mp4, preview_<q>.mp4, last_c1.png, last_b1.png

Command (one GPU; about 30 min per quarter on an A6000):
  python -m guidance.realcam_i2v.scene --object ID_red_car --assets guidance_assets --work work/realcam_i2v \
      --realcam RealCam-I2V/finetune
"""
import argparse
import os
import subprocess
import sys

from . import common as C
from .realcam_run import last_frame

REPO = os.path.dirname(os.path.dirname(C.HERE))
QUARTERS = (("c1", "quarter_right.txt", None), ("b1", "quarter_left.txt", None),
            ("c2", "quarter_right.txt", "c1"), ("b2", "quarter_left.txt", "b1"))
T_NS_SCENE = 800


def preview_env():
    """Open3D renders the preview offscreen; the paper's previews used Mesa's software EGL."""
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.setdefault("EGL_PLATFORM", "surfaceless")
    env.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    mesa = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
    if os.path.exists(mesa):
        env.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", mesa)
    return env


def scene(obj, opt, assets, work, realcam, python=sys.executable):
    W_ = os.path.abspath(C.work_dir(work, obj))
    S = os.path.join(W_, "scene")
    os.makedirs(S, exist_ok=True)
    caption = os.path.abspath(os.path.join(assets, opt["scene_caption"]))
    hold = opt.get("scene_hold", {})
    env = preview_env()
    for q, cam, after in QUARTERS:
        out = os.path.join(S, f"{q}.mp4")
        if os.path.exists(out):
            continue
        start = os.path.join(W_, "input_erased.png") if after is None else os.path.join(S, f"last_{after}.png")
        camera = os.path.join(W_, "cameras", cam)
        prev = os.path.join(S, f"preview_{q}.mp4")
        subprocess.run([python, "-m", "guidance.realcam_i2v.realcam_run", "preview", "--realcam", realcam, "--image", start,
                        "--camera", camera, "--out", prev], check=True, env=env)
        subprocess.run([python, "-m", "guidance.realcam_i2v.realcam_run", "generate", "--realcam", realcam, "--image", start,
                        "--prompt", caption, "--camera", camera, "--seed", str(opt["scene_seed"]), "--out", out,
                        "--preview", prev, "--t_ns", str(T_NS_SCENE), "--mask", hold.get(q, "strict")], check=True, env=env)
        if q in ("c1", "b1"):
            last_frame(out, os.path.join(S, f"last_{q}.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--object", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--realcam", required=True, help="the RealCam-I2V repository's finetune folder")
    ap.add_argument("--videos", default=None)
    a = ap.parse_args()
    v = C.load_videos(a.videos)
    scene(a.object, C.object_options(v, a.object), a.assets, a.work, os.path.abspath(a.realcam))


if __name__ == "__main__":
    main()
