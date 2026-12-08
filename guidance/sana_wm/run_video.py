"""Run the SANA-WM 3D guidance for one video of videos.json, every step in order.

  1 camera_path   the guided camera path from the depth map and the object mask                      (CPU)
  2 scene         SANA-WM's own scene: a plain SANA-WM run from the object-free image and the scene
                  caption along that path (generate.py without a guide)                               (GPU, 48 GB)
  3 render        the 3D asset, placed where the input image shows the object, rendered along the path (GPU)
  4 guide         the guide video: the rendered asset over SANA-WM's own scene (build_guide.py)       (CPU; GPU for the shadow)
  5 guided        SANA-WM from the input image and caption with the guide held in the latents while
                  t >= 600 (generate.py --guide)                                                      (GPU, 48 GB)
  6 refine        SANA-WM's refiner, unchanged                                                        (GPU, about 60 GB)
The depth map (depth.py) and the other per-object inputs are files of the guidance assets.

Command line:
  python -m guidance.sana_wm.run_video OOD_Truck_s1 --benchmark benchmark --assets guidance_assets --work work \
      --sana_root Sana [--steps camera_path,scene,render,guide,guided,refine]
The result is work/<video>/guided_refined_generated.mp4.
"""
import argparse
import os
import subprocess
import sys

from guidance.sana_wm.common import caption_file, find_video, input_image, load_videos, work_dir

STEPS = ("camera_path", "scene", "render", "guide", "guided", "refine")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--sana_root", required=True)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--videos", default=None, help="videos.json (default: the one beside this script)")
    a = ap.parse_args()
    cfg = load_videos(a.videos)
    v = find_video(cfg, a.video)
    obj = v["object"]
    o = {k: os.path.join(a.assets, p) for k, p in cfg["objects"][obj].items()}
    c = {k: os.path.join(a.assets, p) for k, p in cfg["common"].items()}
    w = work_dir(a.work, a.video)
    img, cap = input_image(a.benchmark, obj), caption_file(a.benchmark, obj)
    path = os.path.join(w, "camera_path.npy")
    py = [sys.executable, "-m"]
    cmds = {
        "camera_path": py + ["guidance.sana_wm.camera_path", "--image", img, "--intrinsics", c["intrinsics"],
                             "--benchmark_path", c["benchmark_path"], "--depth", o["depth"], "--mask", o["object_mask"],
                             "--out", w],
        "scene": py + ["guidance.sana_wm.generate", "--sana_root", a.sana_root, "--image", o["object_free_image"],
                       "--caption", o["scene_caption"], "--camera_path", path, "--intrinsics", c["intrinsics"],
                       "--seed", str(v.get("scene_sana_wm_seed", v["sana_wm_seed"])), "--out", w, "--name", "scene"],
        "render": py + ["guidance.sana_wm.render_asset", "--asset", o["asset"], "--placement", o["placement"], "--image", img,
                        "--intrinsics", c["intrinsics"], "--benchmark_path", c["benchmark_path"], "--camera_path", path,
                        "--out", w],
        "guide": py + ["guidance.sana_wm.build_guide", "--image", img, "--intrinsics", c["intrinsics"],
                       "--benchmark_path", c["benchmark_path"], "--camera_path", path, "--depth", o["depth"],
                       "--mask", o["object_mask"], "--scene_video", os.path.join(w, "scene_generated.mp4"),
                       "--asset_render", os.path.join(w, "asset_render.npz"),
                       "--asset_points", os.path.join(w, "asset_points.npz"), "--out", w]
                 + ([] if v.get("ground_contact", True) else ["--no_ground_contact"]),
        "guided": py + ["guidance.sana_wm.generate", "--sana_root", a.sana_root, "--image", img, "--caption", cap,
                        "--camera_path", path, "--intrinsics", c["intrinsics"], "--seed", str(v["sana_wm_seed"]),
                        "--out", w, "--name", "guided", "--guide", os.path.join(w, "guide.npz")],
        "refine": py + ["guidance.sana_wm.refine", "--sana_root", a.sana_root, "--latent", os.path.join(w, "guided_latent.pt"),
                        "--out", w],
    }
    for s in a.steps.split(","):
        print(" ".join(cmds[s]), flush=True)
        subprocess.run(cmds[s], check=True)


if __name__ == "__main__":
    main()
