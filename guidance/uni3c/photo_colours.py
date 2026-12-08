"""Paint the input image's colours back into Uni3C's point cloud and render it again (familiar objects and the Truck).

Uni3C's conditioning render shows the input image's own pixels. For these objects the release holds the point cloud
without the input image's colours (`points.npz`) in place of `render.mp4`. This step paints the colours back from the
input image (the benchmark file). It then renders the point cloud on the 81 cameras as Uni3C's point-cloud render
does: PyTorch3D points of radius 0.008, 8 points per pixel, alpha compositing on black, and frame 0 = the input image.
Run it on a GPU from the Uni3C repository root, with the Uni3C root on `PYTHONPATH`.

    python -m guidance.uni3c.photo_colours --render uni3c/<object>/render --input_image input.png --out work/V/render

`--out` then holds `render.mp4`, `render_mask.mp4` and `cam_info.json`, ready for `--render_path`. The input image's
colours are rebuilt exactly; the script checks them against `colours_md5`. The video matches ours closely but not bit
for bit, because GPU rendering and video encoding round differently from machine to machine.

`points.npz` holds `points` (N x 3), `colours` (N x 3, uint8; zero for the input image's points), and `photo_pixels`:
for each of the first points, the pixel of the input image it comes from (row-major, at the render size).
"""
import argparse
import hashlib
import json
import os
import shutil

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import ToPILImage, ToTensor


def input_colours(input_image, w, h):
    """The input image as Uni3C's cam_render.py reads it: (3, h, w) float32 in [-1, 1]."""
    ref = ImageOps.exif_transpose(Image.open(input_image).convert("RGB")).resize((w, h), Image.Resampling.BICUBIC)
    return ToTensor()(ref) * 2 - 1


def repaint(points_npz, input_image, w, h):
    """Returns points (N, 3), colours for the render (N, 3, float32 in [-1, 1]), the uint8 colours and the md5 check."""
    z = np.load(points_npz)
    pix = torch.from_numpy(z["photo_pixels"].astype(np.int64))
    n = len(pix)
    img0 = input_colours(input_image, w, h)
    photo = img0.reshape(3, -1)[:, pix].T
    c8 = z["colours"].copy()
    c8[:n] = ((photo.numpy() + 1) / 2 * 255).astype(np.uint8)
    rest = torch.tensor((c8[n:].astype(np.float32) + 0.5) / 255 * 2 - 1)   # the 3D asset's colours, from 8 bits
    colours = torch.cat([photo, rest])
    exact = hashlib.md5(np.ascontiguousarray(c8).tobytes()).hexdigest() == str(z["colours_md5"])
    return torch.from_numpy(z["points"]), colours, c8, img0, exact


def render(points, colours, cam_info, img0, device="cuda"):
    """Uni3C's point-cloud render on the cameras of cam_info.json: (n, 3, h, w) float32 in [-1, 1]."""
    import einops
    from pytorch3d.renderer import AlphaCompositor, PerspectiveCameras, PointsRasterizationSettings, PointsRasterizer
    from pytorch3d.structures import Pointclouds
    from src.pointcloud import PointsZbufRenderer, suppress_stdout_stderr

    H, W = cam_info["height"], cam_info["width"]
    K = torch.tensor(cam_info["intrinsic"], dtype=torch.float32)
    c2 = torch.tensor(cam_info["extrinsic"], dtype=torch.float32).inverse().to(device)
    n = len(c2)
    pc = Pointclouds(points=[points.to(device)], features=[colours.to(device)]).extend(n)
    c2[:, :, 0] = -c2[:, :, 0]
    c2[:, :, 1] = -c2[:, :, 1]
    w2 = c2.inverse()
    Kr = K[None].repeat(n, 1, 1).to(device)
    cams = PerspectiveCameras(focal_length=torch.stack([Kr[:, 0, 0], Kr[:, 1, 1]], 1),
                              principal_point=torch.stack([Kr[:, 0, 2], Kr[:, 1, 2]], 1),
                              R=c2[:, :3, :3], T=w2[:, :3, -1], in_ndc=False,
                              image_size=torch.tensor([[H, W]]).repeat(n, 1), device=device)
    rend = PointsZbufRenderer(
        rasterizer=PointsRasterizer(cameras=cams, raster_settings=PointsRasterizationSettings(
            image_size=(H, W), radius=0.008, points_per_pixel=8)),
        compositor=AlphaCompositor(background_color=[0, 0, 0]))
    with suppress_stdout_stderr():
        rgb, _ = rend(pc)
    rgb = einops.rearrange(rgb, "f h w c -> f c h w")
    rgb[0:1] = img0[None].to(device)
    return rgb.float().cpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--render", required=True, help="released folder: points.npz, render_mask.mp4, cam_info.json")
    ap.add_argument("--input_image", required=True, help="the benchmark input image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from diffusers.utils import export_to_video

    cam_info = json.load(open(os.path.join(a.render, "cam_info.json")))
    points, colours, _, img0, exact = repaint(os.path.join(a.render, "points.npz"), a.input_image,
                                              cam_info["width"], cam_info["height"])
    print(f"input image colours {'match the released md5' if exact else 'DIFFER from the released md5: check the input image'}")
    rgb = render(points, colours, cam_info, img0, a.device)
    os.makedirs(a.out, exist_ok=True)
    export_to_video([ToPILImage()((rgb[i] + 1) / 2) for i in range(len(rgb))], os.path.join(a.out, "render.mp4"), fps=16)
    for f in ("render_mask.mp4", "cam_info.json"):
        shutil.copy(os.path.join(a.render, f), os.path.join(a.out, f))
    print(f"wrote {a.out}/render.mp4 ({len(rgb)} frames)")


if __name__ == "__main__":
    main()
