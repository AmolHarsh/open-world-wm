# 3D guidance for SolarWM

SolarWM (SolarWM-5B, distilled stage 2) denoises each chunk of three latent frames in four steps. The guide
enters through its latents (Table 3: latents, 3 of 4). After each of SolarWM's predictions of the clean
latents, the guide video's latents replace that prediction: on the whole frame at steps 1 and 2, on the
latent cells of the 3D asset also at step 3. Step 4 is SolarWM's own prediction, and latent frame 0, the
input image, is never changed. The guided video is generated from the same SolarWM sample as the unguided
one: the same input image, caption, camera trajectory and noise seed.

The guide video shows the 3D asset, placed where the input image shows the object, rendered into SolarWM's
own scene without the original object. `videos.json` lists the 19 guided SolarWM videos, each with one of
three recipes:

| Recipe | Scene of the guide | Camera of the render | Videos |
|---|---|---|---|
| `unguided_scene` | SolarWM's unguided video, with SolarWM's own drawing of the object erased (TRACER masks, LaMa) | SolarWM's camera trajectory | 14 |
| `measured_ground` | the same, with the erase kept to the object and SolarWM's ground kept; the asset stands on that ground with a light contact shadow | the cameras Pi3X measures in the unguided video | 4 |
| `own_scene` | SolarWM's own video of the input image with the object erased, from the scene caption; the asset stands on its ground with a light contact shadow | the rotations of SolarWM's trajectory, about the asset | 1 |

## Inputs

In the `guidance_assets/` data folder:

| File | What it is |
|---|---|
| `assets/<object>/asset.ply` | The 3D asset (TRELLIS Gaussians) |
| `solarwm/<object>/placement.json` | Where the input image shows the object: `A`, `b` (asset to input camera), `centre_cam`, `up_cam` (used by the ground recipes), `Ku` (input camera, 768 x 480) |
| `scenes/<object>/object_free.png`, `scenes/<object>/scene_caption.txt` | The input image with the object erased and the caption without the object (`own_scene` only) |
| `big-lama.pt` | LaMa (big-lama) as TorchScript |

From the unguided SolarWM run of the video (the benchmark's SolarWM samples): the index root, the test index
that holds the sample `s5_<object>` of the video's seed, and the unguided video. The input image (the 960 × 540 copy in
`benchmark/inputs_960x540/`) and the caption come from the benchmark.

Code and weights: SolarWM's released repository with `SolarWM-5B-base` and `SolarWM-5B-sgf-stage2-81f`,
gsplat, carvekit (TRACER B7), the Pi3 code (Pi3X) for `measured_ground` and `own_scene`.

## Stages

Run from the root of this repository. WORK is a work folder for one video, NAME a name for its test index.

**1. The SolarWM sample** (CPU, all recipes). A one-entry test index of the video's sample, and its camera files:

```bash
python -m guidance.solarwm.make_entry --index-root RELEASE --test-index TEST_INDEX --key s5_OBJECT --name NAME \
    --out WORK --noise-seed NOISE_SEED
```

**2. SolarWM's own drawing of the object** (CPU, all recipes). TRACER masks of the unguided video; for videos
with `own_object_mask_extend_up` add `--extend-up` with that value:

```bash
python -m guidance.solarwm.own_object_masks --clip UNGUIDED.mp4 --out WORK/own_object_masks.npz
```

**3. The guide video.**

`unguided_scene` (GPU):

```bash
python -m guidance.solarwm.render_asset --asset assets/OBJECT/asset.ply --placement solarwm/OBJECT/placement.json \
    --camera WORK/camera.npz --intrinsics WORK/intrinsics.npy --out WORK/render.npz
python -m guidance.solarwm.scene_guide --unguided UNGUIDED.mp4 --render WORK/render.npz \
    --masks WORK/own_object_masks.npz --lama big-lama.pt --out WORK/guide.npz
```

`measured_ground` (GPU). The `ground` options of `videos.json` become flags (`"fit": "top"` is `--fit top`, `"erase_box": true` is `--erase-box 1`,
`"shadow": [0.45, 0.35]` is `--shadow 0.45,0.35`, `"pedestal_boxes"` is `--pedestal-boxes '[[...]]'`):

```bash
python -m guidance.solarwm.measure_scene --clip UNGUIDED.mp4 --out WORK/pi3x.npz
python -m guidance.solarwm.ground_guide --scene UNGUIDED.mp4 --pi3x WORK/pi3x.npz --intrinsics WORK/intrinsics.npy \
    --camera WORK/camera.npz --asset assets/OBJECT/asset.ply --placement solarwm/OBJECT/placement.json \
    --masks WORK/own_object_masks.npz --lama big-lama.pt --out WORK/guide.npz [ground options]
```

`own_scene` (GPU). A SolarWM sample of the scene, SolarWM's unguided run on it, Pi3X of the scene, and the guide:

```bash
python -m guidance.solarwm.scene_entry --index-root RELEASE --test-index recipes/NAME/test-index.jsonl.gz \
    --input-image benchmark/inputs_960x540/OBJECT.png --object-free scenes/OBJECT/object_free.png --caption scenes/OBJECT/scene_caption.txt \
    --out-root SCENE_RELEASE --name SCENE_NAME
# SolarWM generates the scene unguided: the command of step 4 with `-m solarwm` in place of
# `-m guidance.solarwm.run_guided --guide ... --`, data.index_root and data.transport.root = SCENE_RELEASE and
# data.test_index = recipes/SCENE_NAME/test-index.jsonl.gz. Its video is SCENE.mp4.
python -m guidance.solarwm.measure_scene --clip SCENE.mp4 --out WORK/pi3x_scene.npz
python -m guidance.solarwm.ground_guide --scene SCENE.mp4 --own-scene 1 --pi3x WORK/pi3x_scene.npz \
    --intrinsics WORK/intrinsics.npy --camera WORK/camera.npz --asset assets/OBJECT/asset.ply \
    --placement solarwm/OBJECT/placement.json --masks WORK/own_object_masks.npz \
    --lama big-lama.pt --out WORK/guide.npz --fit floor --cameras planned
```

**4. The guided video** (GPU, one whole 48 GB card). From the SolarWM repository folder:

```bash
PYTHONPATH=src:/path/to/this/repo python -m torch.distributed.run --standalone --nproc-per-node=1 \
    -m guidance.solarwm.run_guided --guide WORK/guide.npz --pin_log WORK/pin_log.json -- infer \
    --config configs/examples/wan22_ti2v_5b/infer_stage2_sgf_camera_length.yaml \
    --set model.base_path=SolarWM-5B-base --set checkpoint.path=SolarWM-5B-sgf-stage2-81f \
    --set data.index_root=RELEASE --set data.transport.root=RELEASE \
    --set data.test_index=recipes/NAME/test-index.jsonl.gz --set validation.sample_count=1 \
    --set inference.run_id=NAME --set runtime.output_dir=WORK/out
```

The guided video is `WORK/out/runs/NAME/generation/model_self_forcing_nfe4/slot-000000/video.mp4`. With
`-m solarwm` in place of `-m guidance.solarwm.run_guided --guide WORK/guide.npz --pin_log WORK/pin_log.json --`,
the same command gives the unguided video of the sample.

gsplat and LaMa run on a GPU, as for the released guide videos. LaMa on a CPU gives a fill that differs from
the GPU fill by at most 2 grey levels in more than 99% of the filled pixels.

## Files

| File | Stage |
|---|---|
| `make_entry.py` | 1: one-entry test index and camera files of the SolarWM sample |
| `scene_entry.py` | 1, `own_scene`: the SolarWM sample of the scene without the object |
| `own_object_masks.py` | 2: TRACER masks of SolarWM's own drawing of the object |
| `render_asset.py`, `scene_guide.py` | 3, `unguided_scene`: render along SolarWM's trajectory; erase and composite |
| `measure_scene.py`, `ground_guide.py` | 3, `measured_ground` and `own_scene`: Pi3X; the asset on the measured ground |
| `pin.py`, `run_guided.py` | 4: the guide in SolarWM's sampler; SolarWM's own command line |
| `gaussians.py` | the 3D asset placed into camera 0 and rendered on SolarWM's cameras (reading the asset, rotations, the gsplat render, LaMa and video reading: `guidance/common/`) |
