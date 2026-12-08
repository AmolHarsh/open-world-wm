"""Stage 4a (GPU): measure SolarWM's scene video with Pi3X, for the ground_guide.py recipes.

Pi3X (the pose estimator of evaluate/camera.py, same resize rule: about 255k pixels per frame, sides multiples
of 14, Lanczos) runs on every frame of the video at once. Saved: the camera-to-world matrix of every frame (as
Pi3X returns them), the local 3D points and confidence of frame 0 at Pi3X's size, the local points of every
frame at half that size (float16), the confidence at half size, both sizes and Pi3X's metric scale.

Requires the Pi3 code (https://github.com/yyfz/Pi3) importable as `pi3`.

    python -m guidance.solarwm.measure_scene --clip unguided.mp4 --out WORK/pi3x.npz
"""
import argparse

import numpy as np


def measure(clip, model=None):
    import imageio.v3 as iio
    import torch
    from PIL import Image
    from pi3.models.pi3x import Pi3X
    model = model or Pi3X.from_pretrained("yyfz233/Pi3X").cuda().eval()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    vid = np.asarray(iio.imread(clip))
    n, h, w = vid.shape[:3]
    s = (255000 / (h * w)) ** 0.5
    H, W = int(round(h * s / 14) * 14), int(round(w * s / 14) * 14)
    fr = np.stack([np.asarray(Image.fromarray(v).resize((W, H), Image.LANCZOS)) for v in vid])
    imgs = torch.from_numpy(fr).permute(0, 3, 1, 2).float().div_(255.0).cuda()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        res = model(imgs[None])
    c2w = res["camera_poses"][0].float().cpu().numpy()
    lp = res["local_points"][0].float().cpu().numpy()
    cf = res["conf"][0].float().cpu().numpy()[..., 0]
    lph = torch.nn.functional.interpolate(torch.from_numpy(lp).permute(0, 3, 1, 2), scale_factor=0.5, mode="nearest").permute(0, 2, 3, 1).numpy().astype(np.float16)
    return {"c2w": c2w, "lp0": lp[0], "conf0": cf[0], "lp_half": lph, "conf_half": cf[:, ::2, ::2].astype(np.float16),
            "size_hw": np.array([H, W]), "clip_hw": np.array([h, w]), "metric": float(res["metric"][0])}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = measure(a.clip)
    np.savez_compressed(a.out, **out)
    print(f"{len(out['c2w'])} frames -> Pi3X {out['size_hw'][1]}x{out['size_hw'][0]}; metric {out['metric']:.3f}; "
          f"frame-0 median depth {np.median(out['lp0'][..., 2]):.2f}")


if __name__ == "__main__":
    main()
