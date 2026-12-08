# 3D guidance for RealCam-I2V

RealCam-I2V takes the guide through its scene preview. For a flagged video, the 3D asset is placed where the input image shows the object and rendered along the camera trajectory into the model's own scene without the original object. The guide video conditions the first 20 of the 50 denoising steps (t ≥ 600), and the model generates the remaining steps unguided.

The model's own scene is made by RealCam-I2V itself. Starting from the input image with the object erased, it turns a quarter circle to the right and a quarter circle to the left, then a second quarter circle in each direction from the last frame of the first. The guide video joins the two half-circles at 180°: frames 0 to 40 come from the right turn and frames 41 to 80 from the left turn, played backwards. Frame 0 is the input image.

## Stages

Run them in this order for each object. Stages 1 to 5 are made once per object and shared by its two seeds. `R` is the RealCam-I2V repository's `finetune` folder, `A` the guidance assets folder, `W` a work folder, `B` the benchmark folder.

| Stage | What it does | Command | Hardware |
|---|---|---|---|
| 1 | The input image with the object erased (LaMa inside the released erase region) | `python -m guidance.realcam_i2v.erase --object O --benchmark B --assets A --work W --lama big-lama.pt` | CPU |
| 2 | RealCam-I2V's own Metric3D depth of the erased image | `python -m guidance.realcam_i2v.depth --object O --work W --realcam R` | 1 GPU |
| 3 | Ground plane, upright refit, ground contact, the level camera circle (three camera files), renders of the 3D asset and its contact shadow | `python -m guidance.realcam_i2v.place --object O --assets A --work W --orbit_file <the benchmark's RealCam-I2V camera file>` | 1 GPU (gsplat) |
| 4 | The model's own scene: four quarter-turn RealCam-I2V runs | `python -m guidance.realcam_i2v.scene --object O --assets A --work W --realcam R` | 1 GPU, about 2 h |
| 5 | The guide video | `python -m guidance.realcam_i2v.guide --object O --benchmark B --work W` | CPU |
| 6 | The guided video, per seed | `python -m guidance.realcam_i2v.final --object O --seed 1 --benchmark B --work W --realcam R` | 1 GPU, about 30 min |

`realcam_run.py` holds the two RealCam-I2V calls the stages use: its scene preview, and one generation with a held preview. It imports RealCam-I2V's released code unchanged and replaces three lines of `Image2Video.get_image` at import time (the hold mask, the optional erosion, and the preview decoding route).

## Settings

- RealCam-I2V on CogVideoX1.5-5B-I2V with the released 50k-step checkpoint, 81 frames of 1360 × 768 at 16 fps, 50 steps, text guidance 5, camera guidance 1, the negative prompt in `realcam_run.py`. Seeds 1234 and 1334.
- **Own scene (stage 4).** The scene caption, the object's scene seed, and RealCam-I2V's own preview of each start image held while t ≥ 800 (the first 10 steps). The hold mask counts a preview pixel as empty when every channel is at least 245, and RealCam-I2V's 5 × 5 erosion follows.
- **Guided video (stage 6).** The input image and its caption, the orbit camera file, and the guide video held over the whole frame while t ≥ 600 (the first 20 steps), with no erosion.
- **Camera.** A level circle about the vertical line through the placed asset, in RealCam-I2V's own metric depth, with the camera height and pitch of the input view. The orbit has the benchmark's 81 angles, 360/81° apart. The quarter turns have 81 poses 1.125° apart. All poses are written in the coordinates of camera 0.

## Inputs

From the benchmark: the 960 × 540 copy of the input image that RealCam-I2V receives, `inputs_960x540/<object>.png`, and the caption `captions/<object>.txt`.

From the guidance assets, as named in `videos.json`:

| File | What it is |
|---|---|
| `assets/<object>/asset.ply` | The 3D asset (Gaussians) |
| `realcam_i2v/<object>/initial_pose.json` | The asset's pose in the input camera: `A`, `b` (x → A x + b), its centre and the fitting intrinsics `Ku` |
| `realcam_i2v/<object>/footprint.png` | The asset's outline at that pose in RealCam-I2V's 1360 × 768 frame (objects on the ground) |
| `realcam_i2v/<object>/object_mask.png` | The input image's object mask, 960 × 540 (objects whose pose is refitted) |
| `realcam_i2v/<object>/erase_region.png` | The region erased from the input image, 960 × 540 |
| `realcam_i2v/<object>/scene_caption.txt` | The caption of the scene without the object |

Also needed: the benchmark's RealCam-I2V camera file (81 poses, 360/81° apart). `place.py` reads the orbit angles from it, because the camera files are written to 10 decimals and recomputed angles would change their last digits.

Tools: LaMa (big-lama, TorchScript), gsplat, Metric3D (through RealCam-I2V's preview code) and Open3D. The scene previews of the paper were rendered with Mesa's software EGL, which `scene.py` selects.

Environments of the paper's runs: stages 1 and 3 used PyTorch 2.5.1 with gsplat 1.5.3 (LaMa on the CPU with 16 threads); stages 2 and 4 to 6 used RealCam-I2V's environment (PyTorch 2.6.0, Open3D 0.19, imageio-ffmpeg 0.6.0). The CPU stages give byte-identical files in the same environments.

## Options in `videos.json`

`objects` holds one entry per object and `videos` lists the guided videos (object and seed).

| Option | Values | Effect |
|---|---|---|
| `ground.region` | `footprint` (default), `lower`, `none` | Where the ground plane is fitted: a band round the footprint, the image below 0.45 of its height, or no ground (camera up, 1.5 m) |
| `ground.threshold` | 0.02 (default) | RANSAC inlier distance, as a share of the depth |
| `ground.pitch_only` | true / false | Keep the ground's pitch and drop its roll |
| `ground.level_camera` | true / false | Level camera; the height comes from the depth at the footprint's lowest rows |
| `refit` | true (default) / false | Refit the heading, scale and shift after the upright turn, or keep the initial pose exactly |
| `heading_window_deg`, `heading_step_deg` | 10 and 2 (defaults) | The heading search of the refit |
| `feet_at_input_depth` | true / false | Scale the asset so its feet lie at the depth seen at the footprint's lowest rows, instead of on the ground plane |
| `drop_loose_pieces` | true / false | Remove the asset's Gaussians outside its largest connected piece, after the fit |
| `camera_circle` | `centre`, `up` | A given camera circle instead of the one about the placed asset: the camera files turn about `centre` and `up`, and the asset is rendered turning about `centre` with its own ground's up |
| `shadow` | `contact`, `soft`, `none` | The shadow drawn on the scene: contact discs (darkening 0.55 × alpha), a soft and a tight shadow (0.18 and 0.20, blurred by 8 and 4 px), or none |
| `scene_seed` | 1234 / 1334 | Seed of the four scene runs |
| `scene_hold` | per quarter: `strict` (default) or `default` | The hold mask of a scene run; `default` is RealCam-I2V's own rule (any pixel that is not pure white) |
| `guide_last_scene_frame` | per quarter, a frame number | The last frame of that quarter the guide may use |
| `guide_drop_specks` | true / false | Per guide frame, remove alpha pieces smaller than 2 % of the largest |
| `erase_dark_refill` | true / false | A second LaMa pass on the pixels of the erased region darker than 0.6 × the ring round it |
| `erase_dark_refill_top_rows` | a row count | A second LaMa pass on the dark pixels of the erased region within that many top rows |
