# 3D guidance for GEN3C

The guide enters GEN3C through its 3D cache and its latents, for 19 of the 35 denoising steps (Table 3).
- **3D cache.** GEN3C's 3D cache of the input image holds the 3D asset, placed where the input image shows the object.
- **Latents.** A guide video, the 3D asset rendered along the camera trajectory into GEN3C's own scene without the original object, is encoded with GEN3C's tokenizer. The sample is held to it on the whole frame after steps 1-15 and on the object's latent cells after steps 16-19. Steps 20-35 run unguided.

`videos.json` lists the 28 guided GEN3C videos with their inputs and options. Paths in it are relative to the `guidance_assets/` data folder. The input image and the caption come from the benchmark.

## Inputs per video (`guidance_assets/`)

| File | What it is |
|---|---|
| `assets/<object>/asset.ply` | The 3D asset (TRELLIS Gaussians) |
| `gen3c/<object>/cache.npz` | GEN3C's 3D cache of the input image with the 3D asset placed where the input image shows the object (slot 0: the input image's points; slot 1: the object's points; 121 cameras of GEN3C's circle). For the familiar objects it comes without the input image's colours (stage 0) |
| `gen3c/<object>/placement.json` | `{"A", "b"}`: the similarity that puts `asset.ply` at its place in the cache |
| `scenes/<object>/object_free*.png` | The input image with the object erased. For the familiar objects it comes as its erase region (stage 0) |
| `scenes/<object>/scene_caption*.txt` | The caption without the object, for GEN3C's own scene |
| `gen3c/<object>_s<seed>/input_object_mask.npz` | TRACER mask of the input image's object (only where `videos.json` names it) |
| `big-lama.pt` | LaMa (big-lama) as TorchScript |

## Setup

GEN3C reads the 3D cache from an npz file through `gen3c_multiview_points.py`, a points-mode version of GEN3C's `gen3c_dynamic.py`. Create it from the GEN3C repository (https://github.com/nv-tlabs/GEN3C, commit `db2ffe12`):

```bash
cd GEN3C
cp cosmos_predict1/diffusion/inference/gen3c_dynamic.py cosmos_predict1/diffusion/inference/gen3c_multiview_points.py
patch cosmos_predict1/diffusion/inference/gen3c_multiview_points.py < /path/to/guidance/gen3c/patches/gen3c_multiview_points.diff
```

Without apex installed, also apply `patches/apex_optional.diff` with `git apply`. It makes two training-only imports optional and does not change inference.

## Stages

Run from the GEN3C repository root with this repository on `PYTHONPATH`. `GEN3C_ARGS` stands for the arguments of every GEN3C run:

```bash
GEN3C_ARGS="--checkpoint_dir CKPT --num_video_frames 121 --seed SEED --disable_prompt_upsampler --disable_guardrail --save_buffer \
            --offload_diffusion_transformer --offload_tokenizer --offload_text_encoder_model"
```

`SEED` is `gen3c_seed` in `videos.json` (1 or 101). GEN3C's output shows the rendered cache next to the generated view, and the generated view is its last 1280 columns.

**0. Input image colours** (familiar objects, `"photo_colours": true` in `videos.json`; CPU). Their cache comes with every point position but without the input image's colours. Their object-free image, where `videos.json` names one, comes as its erase region (`erase_region`; add `--dark_refill` where `erase_dark_refill` is true). Both are rebuilt from the benchmark input image, bit for bit:

```bash
python -m guidance.gen3c.photo_colours --cache cache.npz --input_image input.png --out work/V/cache.npz
python -m guidance.common.object_free --input_image input.png --erase_region erase_region.png --lama big-lama.pt --out work/V/object_free.png
```

Use `work/V/cache.npz` and `work/V/object_free.png` in the stages below.

**1. First pass** (videos with `"background": "first_pass"`). GEN3C runs on the cache with the 3D asset as points, then TRACER marks GEN3C's drawing of the object in every frame of the generated view:

```bash
python -m guidance.gen3c.run_gen3c -- $GEN3C_ARGS --npz_path cache.npz --prompt "$(cat caption.txt)" \
    --video_save_folder work/V --video_save_name first_pass
# the generated view: the last 1280 columns of every frame, written with imageio (same fps, quality 9, macro_block_size 1)
# TRACER (B7) on each frame of that video, resized to 512x512 and the mask resized back, > 127.5 -> work/V/tracer.npz ({"mask": (121, H, W) bool})
```

**2. Settle the 3D asset and set the trajectory** (every video with a `correct_placement` entry; CPU):

```bash
python -m guidance.gen3c.correct_placement --cache cache.npz --asset asset.ply --placement placement.json \
    --object_free_image object_free.png --placement_mode on_ground --trajectory level --out work/V
```

Pass the options of `correct_placement` in `videos.json` as flags (`"rest": "length"` becomes `--rest length`, `"turn_180": true` becomes `--turn_180`). `"input_object_mask": "first_pass_tracer"` means `--input_object_mask work/V/tracer.npz`. Without an object-free image, add `--lama big-lama.pt`. The step writes `cache_guided.npz`, `placement_guided.json`, and `cache_scene.npz` for the own scene.

**3. GEN3C's own scene** (videos with `"background": "own_scene"`). GEN3C runs on the scene cache with the scene caption:

```bash
python -m guidance.gen3c.run_gen3c -- $GEN3C_ARGS --npz_path work/V/cache_scene.npz --prompt "$(cat scene_caption.txt)" \
    --video_save_folder work/V --video_save_name scene
```

**4. Guide video** (GPU):

```bash
python -m guidance.gen3c.render_guide --cache work/V/cache_guided.npz --asset asset.ply --placement work/V/placement_guided.json \
    --background own_scene --background_clip work/V/scene.mp4 --out work/V/guide.npz
python -m guidance.gen3c.render_guide --cache work/V/cache_guided.npz --asset asset.ply --placement work/V/placement_guided.json \
    --background first_pass --background_clip work/V/first_pass.mp4 --tracer work/V/tracer.npz \
    --first_pass_cache cache.npz --lama big-lama.pt --out work/V/guide.npz
```

Use `--first_pass_cache` only where `"erase_cache_object": true`. For the two videos without a `correct_placement` entry, use `cache.npz` and `placement.json` in place of the step 2 outputs.

**5. Guided run**:

```bash
python -m guidance.gen3c.run_gen3c --guide work/V/guide.npz -- $GEN3C_ARGS --npz_path work/V/cache_guided.npz \
    --prompt "$(cat caption.txt)" --video_save_folder work/V --video_save_name guided
```

The guided video is the last 1280 columns of `work/V/guided.mp4`. `work/V/guided_guide.json` lists the held steps: the whole frame after steps 1-15 (noise level down to 2.44) and the object cells after steps 16-19 (down to 0.833).

## Reproducibility

The steps before the GEN3C runs give our files bit for bit (stage 0, stage 2 and the guide video). GEN3C's own sampling does not repeat exactly on a GPU: two runs of the same command on the same card differ by about 1.9 grey levels on average (PSNR 39 dB), with the same held steps.

## Files

| File | Stage |
|---|---|
| `photo_colours.py` | 0: the input image's colours, painted back into the cache of a familiar object |
| `correct_placement.py` | 2: ground plane, settling of the 3D asset, level trajectory, object-free start image, scene cache |
| `render_guide.py` | 4: gsplat render of the 3D asset over GEN3C's own scene |
| `run_gen3c.py` | 1, 3, 5: GEN3C's points-mode inference script, unchanged, with the guide added for stage 5 |
| `patches/` | `gen3c_multiview_points.diff` (the points-mode script from `gen3c_dynamic.py`), `apex_optional.diff` |
| `splat.py` | The 3D asset's Gaussians moved by a similarity into the cache (also used by Uni3C). Reading the asset, the gsplat render, LaMa and video reading are in `guidance/common/` |
