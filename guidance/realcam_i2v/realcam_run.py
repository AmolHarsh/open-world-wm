"""RealCam-I2V calls used by the guidance: its scene preview, and one generation with a held preview.

RealCam-I2V's scene-constrained noise shaping blends the noised latents of a preview video into its own latents while the
timestep t >= t_NS. Its released code holds every preview pixel that is not pure white, eroded by a 5 x 5 filter. This
wrapper imports the released `finetune/image_to_video.py` unchanged and replaces three lines of `Image2Video.get_image`
at import time:
  * the hold mask can be given explicitly (default: RealCam-I2V's own rule);
  * the 5 x 5 erosion can be skipped (used when the whole frame is held);
  * the preview is decoded on the CPU and the VAE is moved to the GPU before it encodes the preview (the route the paper's
    runs used; it gives the same frames and makes the encoding run on the GPU).
Everything else is RealCam-I2V's own code and defaults: CogVideoX1.5-5B-I2V with the released 50k-step RealCam-I2V
checkpoint, 81 frames of 1360 x 768 at 16 fps, 50 steps, text guidance 5, camera guidance 1.

Subcommands (run from anywhere; --realcam is the RealCam-I2V repository's `finetune` folder):
  python -m guidance.realcam_i2v.realcam_run preview  --realcam R --image IMG --camera CAM.txt --out PREVIEW.mp4
  python -m guidance.realcam_i2v.realcam_run generate --realcam R --image IMG --prompt CAPTION.txt --camera CAM.txt \
      --seed 1234 --out OUT.mp4 [--preview PREVIEW.mp4 --t_ns 800 --mask strict|default|whole]
The preview renders with Open3D's offscreen renderer; the paper's previews used Mesa's software EGL
(EGL_PLATFORM=surfaceless, LIBGL_ALWAYS_SOFTWARE=1).
"""
import argparse
import inspect
import json
import os
import shutil
import sys
import tempfile
import textwrap
import types

import numpy as np

MODEL = "cogvideox1.5_controlnetxs_realcam-i2v_50k"
NEGATIVE = ("The video is not of a high quality, it has a low resolution. Watermark present in each frame. "
            "The background is solid. Strange body and strange trajectory. Distorted objects.")
DEPTH_MODEL = "pretrained/Metric3D/metric_depth_vit_large_800k.pth"
STRICT_WHITE = 245     # strict hold: a preview pixel is empty when every channel is >= 245


def enter_realcam(realcam):
    """Make RealCam-I2V's finetune folder the working directory and importable (its paths are relative to it)."""
    realcam = os.path.abspath(realcam)
    sys.path.insert(0, realcam)
    sys.path.insert(0, os.path.dirname(realcam))
    os.chdir(realcam)
    return realcam


def no_display():
    """RealCam-I2V's preview code opens a virtual X display; Open3D renders headless through EGL, so the display is a no-op."""
    fake = types.ModuleType("pyvirtualdisplay")

    class NullDisplay:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    fake.Display = NullDisplay
    sys.modules["pyvirtualdisplay"] = fake


def strict_mask(preview_mp4, white=STRICT_WHITE):
    """Hold mask of a preview: covered where some channel is below `white`; frame 0 (the start image) is fully held."""
    import imageio
    M = np.stack([(np.asarray(f).min(-1) < white).astype(np.float16) for f in imageio.get_reader(preview_mp4)])
    M[0] = 1.0
    return M


def last_frame(mp4, png):
    """The last frame of a video, written as a PNG (the start image of the next quarter turn)."""
    import cv2
    c = cv2.VideoCapture(mp4)
    n = int(c.get(7))
    c.set(1, n - 1)
    ok, f = c.read()
    assert ok, mp4
    cv2.imwrite(png, f)


# ---------------------------------------------------------------- RealCam-I2V's scene preview
def preview(realcam, image, camera, out, frames=81, height=768, width=1360):
    """RealCam-I2V's own preview: Metric3D depth of the start image, its point cloud re-rendered along the camera file."""
    camera, out, image = os.path.abspath(camera), os.path.abspath(out), os.path.abspath(image)
    enter_realcam(realcam)
    sys.path.append(os.path.join(os.getcwd(), "Metric3D"))
    no_display()
    import imageio
    import torch
    from einops import rearrange
    from PIL import Image
    from image_to_video import _resize_for_rectangle_crop, camera_pose_lerp
    import demo.preview as pv

    img = np.array(Image.open(image).convert("RGB"))
    fr = rearrange(torch.from_numpy(img), "h w c -> c 1 h w")
    fr, rH, rW = _resize_for_rectangle_crop(fr, height, width)
    fr = rearrange(fr, "c 1 h w -> 1 h w c").numpy()
    data = torch.from_numpy(np.loadtxt(camera, comments="https"))
    w2c = data[:, 7:].reshape(-1, 3, 4)
    w2c4 = torch.cat([w2c, torch.tensor([[[0, 0, 0, 1]]] * len(w2c))], 1)
    c2w = camera_pose_lerp(w2c4.inverse(), frames)[:frames]
    w2cs = c2w.inverse().numpy()
    fx = fy = 0.5 * max(rH, rW)
    intr = [fx, fy, 0.5 * rW, 0.5 * rH]
    prev = pv.Previewer(DEPTH_MODEL)
    depths = prev.estimate_depths(fr, intr)
    previews = prev.render_previews(fr[0], depths[0], intr, w2cs)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    imageio.mimsave(out, previews, fps=16)


# ---------------------------------------------------------------- one generation with a held preview
_HOLD = {"mask": None, "erode": True}


def _mask_hook(scene_frames):
    import torch
    if _HOLD["mask"] is None:                                  # RealCam-I2V's own rule: not pure white
        return (scene_frames < 1).float().amax(0, keepdim=True)
    m = torch.from_numpy(_HOLD["mask"].astype(np.float32)).to(scene_frames.device)
    assert tuple(m.shape) == tuple(scene_frames.shape[1:]), (m.shape, scene_frames.shape)
    return m[None]


def _erode_hook(scene_mask, kernel_size=5, threshold=1.0):
    if not _HOLD["erode"]:
        return scene_mask
    from models.camera_controller.utils import apply_thresholded_conv
    return apply_thresholded_conv(scene_mask, kernel_size=kernel_size, threshold=threshold)


def _patch_get_image(itv):
    src = textwrap.dedent(inspect.getsource(itv.Image2Video.get_image))
    decode_up = "scene_frames = VideoDecoder(preview_video, device=str(self.device))[:]"
    decode_cpu = 'scene_frames = VideoDecoder(preview_video, device="cpu")[:].to(self.device)'
    if decode_up in src:
        assert src.count(decode_up) == 1, "RealCam-I2V get_image changed"
        src = src.replace(decode_up, "self.vae.to(self.device); " + decode_cpu)
    else:
        assert src.count(decode_cpu) == 1 and src.count("self.vae.to(self.device)") >= 2, "RealCam-I2V get_image changed"
    mask_line = "scene_mask = (scene_frames < 1).float().amax(0, keepdim=True)"
    erode_line = "scene_mask = apply_thresholded_conv(scene_mask, kernel_size=5, threshold=1.0)"
    assert src.count(mask_line) == 1 and src.count(erode_line) == 1, "RealCam-I2V get_image changed"
    src = src.replace(mask_line, "scene_mask = _MASK_HOOK(scene_frames)")
    src = src.replace(erode_line, "scene_mask = _ERODE_HOOK(scene_mask, kernel_size=5, threshold=1.0)")
    itv.__dict__["_MASK_HOOK"] = _mask_hook
    itv.__dict__["_ERODE_HOOK"] = _erode_hook
    ns = {}
    exec(compile(src, itv.__file__, "exec"), itv.__dict__, ns)
    itv.Image2Video.get_image = ns["get_image"]


def generate(realcam, image, prompt_file, camera, seed, out, preview_mp4=None, t_ns=900, mask="default",
             frames=81, height=768, width=1360):
    """One RealCam-I2V video. With a preview, it is held while t >= t_ns; `mask` = default (RealCam-I2V's own rule,
    eroded), strict (near-white counted as empty, eroded) or whole (every pixel held, no erosion)."""
    image, prompt_file, camera, out = map(os.path.abspath, (image, prompt_file, camera, out))
    preview_mp4 = os.path.abspath(preview_mp4) if preview_mp4 else None
    from pathlib import Path
    from PIL import Image
    prompt = Path(prompt_file).read_text().strip()
    img = np.array(Image.open(image).convert("RGB"))
    if preview_mp4 and mask == "strict":
        _HOLD.update(mask=strict_mask(preview_mp4), erode=True)
    elif preview_mp4 and mask == "whole":
        _HOLD.update(mask=np.ones((frames, height, width), np.uint8), erode=False)
    else:
        _HOLD.update(mask=None, erode=True)
    tmp = tempfile.mkdtemp(prefix="realcam_")
    poses = os.path.join(tmp, "camera_poses.json")
    json.dump({"guide_camera": camera}, open(poses, "w"))
    enter_realcam(realcam)
    import image_to_video as itv
    _patch_get_image(itv)
    i2v = itv.Image2Video(result_dir=tmp, model_meta_path="demo/models.json", camera_pose_meta_path=poses, save_fps=16, device="cuda")
    path = i2v.get_image(model_name=MODEL, ref_img=img, prompt=prompt, negative_prompt=NEGATIVE, camera_pose_type="guide_camera",
                         steps=50, trace_extract_ratio=1.0, trace_scale_factor=1.0, camera_cfg=1.0, text_cfg=5.0, seed=seed,
                         noise_shaping=bool(preview_mp4), preview_video=preview_mp4, noise_shaping_minimum_timesteps=t_ns,
                         video_shape=(frames, height, width))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    shutil.move(path, out)
    shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preview")
    p.add_argument("--realcam", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--camera", required=True)
    p.add_argument("--out", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--realcam", required=True)
    g.add_argument("--image", required=True)
    g.add_argument("--prompt", required=True)
    g.add_argument("--camera", required=True)
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--preview", default=None)
    g.add_argument("--t_ns", type=int, default=900)
    g.add_argument("--mask", choices=["default", "strict", "whole"], default="default")
    a = ap.parse_args()
    if a.cmd == "preview":
        preview(a.realcam, a.image, a.camera, a.out)
    else:
        generate(a.realcam, a.image, a.prompt, a.camera, a.seed, a.out, a.preview, a.t_ns, a.mask)


if __name__ == "__main__":
    main()
