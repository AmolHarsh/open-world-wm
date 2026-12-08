# 3D guidance for Uni3C

The guide enters Uni3C through its point cloud and its latents, for 30 of the 40 denoising steps (Table 3).
- **Point cloud.** Uni3C's point cloud of the input image holds the 3D asset, placed where the input image shows the object. Its render along the camera trajectory conditions Uni3C's controller.
- **Latents.** A first pass runs Uni3C on that render. The guide video is then the 3D asset rendered along the same trajectory into the first-pass clip, with Uni3C's own drawing of the object erased. It is encoded with Uni3C's VAE. The sample is held to it on the whole frame for steps 1-20 and on the object's latent cells for steps 21-30. Steps 31-40 run unguided.

`videos.json` lists the 10 guided Uni3C videos. Paths in it are relative to the `guidance_assets/` data folder. The input image and the caption come from the benchmark.

## Inputs per video (`guidance_assets/`)

| File | What it is |
|---|---|
| `assets/<object>/asset.ply` | The 3D asset (TRELLIS Gaussians) |
| `uni3c/<object>/render/` | Uni3C's conditioning for the trajectory: `render.mp4` and `render_mask.mp4` (the point cloud with the 3D asset, rendered on the 81 cameras), `cam_info.json` (the cameras). For the familiar objects `points.npz` (the point cloud without the input image's colours) takes the place of `render.mp4` (stage 0) |
| `uni3c/<object>_s<seed>/placement.json` | `{"s", "R", "t"}`: the asset's place in that point cloud, world = s R x + t |
| `big-lama.pt` | LaMa (big-lama) as TorchScript |

## Stages

Run from the Uni3C repository root, with the Uni3C root and this repository on `PYTHONPATH`. `SEED_ARG` is empty for seed 1 (Uni3C's default 1024) and `--seed 1124` for seed 2.

**0. Conditioning render** (familiar objects and the Truck, `"photo_colours": true` in `videos.json`; GPU). Their point cloud comes without the input image's colours, and Uni3C's render, which shows the input image's own pixels, is not included. The step paints the input image's colours back into the point cloud from the benchmark input image, then renders it on the 81 cameras:

```bash
python -m guidance.uni3c.photo_colours --render render/ --input_image input.png --out work/V/render
```

Use `work/V/render/` as `render/` below. The colours are rebuilt exactly. The video can differ from ours by rounding, since GPU rendering and video encoding vary between machines.

**1. First pass.** Uni3C's `cam_control.py`, unchanged:

```bash
python -m guidance.uni3c.run_uni3c -- --reference_image input.png --render_path render/ --output_path work/V/first_pass.mp4 \
    --prompt "$(cat caption.txt)" --nframe 81 $SEED_ARG
```

**2. TRACER masks** of every frame of `work/V/first_pass.mp4` (TRACER B7, 512 px input, threshold 127.5) go to `work/V/tracer.npz` as `{"mask": (81, h, w) bool}`.

**3. Guide video** (GPU):

```bash
python -m guidance.uni3c.render_guide --cameras render/cam_info.json --asset asset.ply --placement placement.json \
    --first_pass_clip work/V/first_pass.mp4 --input_image input.png --tracer work/V/tracer.npz --lama big-lama.pt \
    --out work/V/guide.npz            # add --column_up where videos.json says "column_up": true
```

**4. Guided run**:

```bash
python -m guidance.uni3c.run_uni3c --guide work/V/guide.npz --clear_frac 0.5 --pin_frac 0.75 -- --reference_image input.png \
    --render_path render/ --output_path work/V/guided.mp4 --prompt "$(cat caption.txt)" --nframe 81 $SEED_ARG
```

`--clear_frac 0.5` holds the whole frame after steps 1-20, where the noise level falls from 1 to 0.83. `--pin_frac 0.75` holds the object's cells after steps 21-30, down to 0.625.

## Reproducibility

Uni3C's loader asks the Hugging Face hub about its base model even when the weights are cached, so run it with network access. With the same guide, stage 4 gave our video bit for bit on an H200.

## Files

| File | Stage |
|---|---|
| `photo_colours.py` | 0: the input image's colours, painted back into the point cloud of a familiar object, and its render |
| `run_uni3c.py` | 1, 4: Uni3C's `cam_control.py`, unchanged, with the guide added for stage 4 |
| `render_guide.py` | 3: gsplat render of the 3D asset over the first-pass clip with Uni3C's object erased |

The 3D asset's Gaussians are moved into place by `guidance/gen3c/splat.py`. Reading the asset, the gsplat render, LaMa and video reading come from `guidance/common/`.
