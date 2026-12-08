# Shared guidance steps and helpers

This folder holds the steps every model shares, from the input image to the 3D asset, and the helpers that the model folders import.

## From the input image to the 3D asset

Every model's guidance starts from the same 3D asset of the object. It is made in four steps from the input image and its caption.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1. Cut-out | `cutout.py` | the input image | `object_mask.npz`, `cutout.png` |
| 2. Synthesized views | `synthesize_views.py` | `cutout.png`, the caption | `view_090.png`, `view_180.png` and their prompts |
| 3. Object crops | `prepare_views.py` | the input image, `view_090.png`, `view_180.png` | `{input,090,180}_obj.png`, `{input,090,180}_objmask.png`, `masks.npz`, `crop_boxes.json` |
| 4. 3D asset | `lift.py` | the object crops | the 3D asset (PLY of 3D Gaussians) |

The released `guidance_assets/assets/<object ID>/` folders hold the synthesized views at 90° and 180° and the 3D asset of every object that received guidance. The steps below make the same files for a new object.

## Commands

Run from the repository root. `OUT` is the object's working folder.

```bash
python -m guidance.common.cutout --image INPUT.png --out-dir OUT
GEMINI_API_KEY=... python -m guidance.common.synthesize_views --cutout OUT/cutout.png --caption CAPTION.txt --out-dir OUT
python -m guidance.common.prepare_views --image INPUT.png --view90 OUT/view_090.png --view180 OUT/view_180.png --out-dir OUT
python -m guidance.common.lift --dir OUT --out OUT/asset.ply
```

## What each step does

1. **Cut-out.** TRACER (salient-object masks) finds the object in the input image. Pieces smaller than 20% of the largest piece are dropped and holes are filled. The object is shown on plain grey, cropped around it at 16:9 and resized to 960 pixels wide. The viewpoint stays that of the input image.
2. **Synthesized views.** Gemini 3 Pro Image (`gemini-3-pro-image-preview`, image output, 16:9, 2K) receives the cut-out and a prompt with the caption. It draws the object on a plain light-grey background as seen after the camera has walked a quarter circle (90°) and half a circle (180°) around it, to the right of the input view. The prompt text is in `synthesize_views.py`.
3. **Object crops.** TRACER masks each of the three pictures. The masks of the synthesized views are refined by modelling their plain background. Each picture keeps its main object, the rest is painted grey, and a 16:9 crop of 896 × 504 pixels is taken in which the object spans 62% of the width.
4. **3D asset.** TRELLIS (`TRELLIS-image-large`) lifts the three crops, each with its mask as alpha, in its multi-image mode: seed 1, 12 steps with guidance strength 7.5 for the sparse structure and 12 steps with strength 3 for the structured latent. The output is TRELLIS's 3D Gaussians.

## Requirements

- Steps 1 and 3: `carvekit` (TRACER, weights `Carve/tracer_b7` from the Hugging Face Hub), `huggingface_hub`, `numpy`, `scipy`, `pillow`. They run on a CPU.
- Step 2: `requests` and a Gemini API key in `GEMINI_API_KEY`.
- Step 4: a GPU and TRELLIS (https://github.com/microsoft/TRELLIS) importable as `trellis`, with its own requirements.

## Helpers used by the model folders

| File | What it does |
|---|---|
| `gaussians.py` | Reads the 3D asset (PLY of 3D Gaussians), quaternion and rotation helpers, and the gsplat render used by every model (antialiased, colour divided by alpha) |
| `lama.py` | LaMa (big-lama) fill of a masked region; frames whose sides are not multiples of 8 are padded by reflection first |
| `video.py` | Video frames as RGB arrays (OpenCV) |
| `object_free.py` | The input image with the original object erased, from its erase region (used for the familiar objects and by RealCam-I2V's erase step) |
| `masks.py` | TRACER masks (used by the cut-out, the object crops and SolarWM's own-object masks) |
