# 3D guidance for SANA-WM

SANA-WM takes the guide through its latents. The guide video is the 3D asset, placed where the input image shows the object, rendered along the camera path into the model's own scene without the original object. During the early denoising steps (timestep t >= 600 of 1000), the latents of every generated frame are set to the guide's latents, noised to the current level. With SANA-WM's 60-step schedule (flow shift 9.8) that is 52 of the 60 steps. The model generates the remaining 8 steps unguided, and SANA-WM's refiner runs unchanged.

The model's own scene is a plain SANA-WM run along the same camera path, from the input image with the object erased and a caption without the object.

## Steps

Run every step of one video with `python -m guidance.sana_wm.run_video <video> --benchmark benchmark --assets guidance_assets --work work --sana_root Sana`. The video names and their options are in `videos.json`. The steps are:

| Step | Script | What it does | Hardware |
|---|---|---|---|
| 1 | `camera_path.py` | The camera path. It is SANA-WM's benchmark orbit, except when the input image shows a ground: then the camera circles the ground's normal through the same orbit centre and keeps its height and pitch above the ground. | CPU |
| 2 | `generate.py` (no guide) | The model's own scene without the original object: SANA-WM from the object-free image and the scene caption, along the camera path. | GPU, 48 GB |
| 3 | `render_asset.py` | The 3D asset, placed by `placement.json`, rendered with gsplat from the 481 cameras of the path. | GPU |
| 4 | `build_guide.py` | The guide video: the rendered asset over the scene video. When a ground is found, the asset stands on the ground plane and gets a soft contact shadow. | CPU with about 5 GB of memory, plus a GPU for the shadow |
| 5 | `generate.py --guide` | SANA-WM from the input image and caption, with the guide held in the latents while t >= 600. | GPU, 48 GB |
| 6 | `refine.py` | SANA-WM's LTX-2 refiner (3 steps), unchanged. | GPU with more than 48 GB |

The command line of each step:

```bash
W=work/OOD_Truck_s1; A=guidance_assets; O=$A/sana_wm/OOD_Truck
python -m guidance.sana_wm.camera_path --image benchmark/inputs_960x540/OOD_Truck.png --intrinsics $A/sana_wm/intrinsics.npy \
    --benchmark_path $A/sana_wm/benchmark_camera_path.npy --depth $O/depth.npy --mask $O/object_mask.npz --out $W
python -m guidance.sana_wm.generate --sana_root Sana --image $O/object_free_image.png --caption $O/scene_caption.txt \
    --camera_path $W/camera_path.npy --intrinsics $A/sana_wm/intrinsics.npy --seed 42 --out $W --name scene
python -m guidance.sana_wm.render_asset --asset $A/assets/OOD_Truck/asset.ply --placement $O/placement.json \
    --image benchmark/inputs_960x540/OOD_Truck.png --intrinsics $A/sana_wm/intrinsics.npy \
    --benchmark_path $A/sana_wm/benchmark_camera_path.npy --camera_path $W/camera_path.npy --out $W
python -m guidance.sana_wm.build_guide --image benchmark/inputs_960x540/OOD_Truck.png --intrinsics $A/sana_wm/intrinsics.npy \
    --benchmark_path $A/sana_wm/benchmark_camera_path.npy --camera_path $W/camera_path.npy --depth $O/depth.npy \
    --mask $O/object_mask.npz --scene_video $W/scene_generated.mp4 --asset_render $W/asset_render.npz \
    --asset_points $W/asset_points.npz --out $W
python -m guidance.sana_wm.generate --sana_root Sana --image benchmark/inputs_960x540/OOD_Truck.png \
    --caption benchmark/captions/OOD_Truck.txt --camera_path $W/camera_path.npy --intrinsics $A/sana_wm/intrinsics.npy \
    --seed 42 --out $W --name guided --guide $W/guide.npz
python -m guidance.sana_wm.refine --sana_root Sana --latent $W/guided_latent.pt --out $W
```

The guided video is `work/<video>/guided_refined_generated.mp4`.

## Inputs

From the benchmark:
- `benchmark/inputs_960x540/<object>.png`, the 960 × 540 copy of the input image that SANA-WM receives.
- `benchmark/captions/<object>.txt`, the caption.

From the guidance assets (`guidance_assets/`), shared by all videos:
- `sana_wm/intrinsics.npy`, the 3x3 intrinsics file that SANA-WM receives, also for the unguided videos.
- `sana_wm/benchmark_camera_path.npy`, SANA-WM's benchmark orbit (481 camera-to-world matrices, OpenCV axes).

From the guidance assets, one set per object (paths in `videos.json`):
- `assets/<object>/asset.ply`, the 3D asset (3D Gaussians). SANA-WM's auto-rickshaw used a second asset file, `asset_2.ply`.
- `sana_wm/<object>/placement.json`, the map x -> A x + b that places the asset in SANA-WM's first camera (OpenCV axes), where the input image shows the object.
- `sana_wm/<object>/object_mask.npz`, the object's mask in SANA-WM's 1280 x 704 crop of the input image (key `MASK`).
- `sana_wm/<object>/depth.npy`, the metric depth of that crop. It is the output of `depth.py` (Metric3D), which is not needed to rerun the guidance.
- `sana_wm/<object>/object_free_image.png`, the input image with the object erased by LaMa (big-lama). Where the image shows them, the erased region also covers the object's cast shadow, its reflection and thin parts outside its mask.
  - For the familiar objects and the Truck, the object-free image comes as its erase region (`erase_region` in `videos.json`). Rebuild it from the benchmark input image before stage 2, bit for bit: `python -m guidance.common.object_free --input_image benchmark/inputs_960x540/OBJECT.png --erase_region erase_region.png --lama big-lama.pt --out object_free_image.png`, adding `--dark_refill_top_rows 60` where `videos.json` names it.
- `sana_wm/<object>/scene_caption.txt`, the caption without the sentences about the object.

Per video (`videos.json`):
- `sana_wm_seed`, SANA-WM's seed: 42 for seed 1 and 142 for seed 2.
- `scene_sana_wm_seed`, the seed of the scene video when it differs from `sana_wm_seed`.
- `ground_contact: false`, which keeps the scene as it is even where a ground is found.

## Software

- **SANA-WM.** Use the SANA-WM release of the Sana repository with the `SANA-WM_bidirectional` weights. `generate.py` and `refine.py` import its `inference_video_scripts/inference_sana_wm.py` unchanged. The guide is added by wrapping SANA-WM's VAE encode call and its flow-Euler sampler. SANA-WM's loader asks the Hugging Face hub about its text encoder even when the weights are cached, so run it with network access.
- **gsplat**, for `render_asset.py` and the contact shadow.
- **OpenCV**, used to read the scene video.
- **RealCam-I2V's `finetune/` code with Metric3D**, needed only for `depth.py`.

## Determinism

- **Steps 1 and 4** are deterministic on a CPU. With another numpy version, the camera path can differ by about 1e-15.
- **Step 4** reads the scene video with OpenCV, so its frames depend on OpenCV's video decoder. Its contact shadow is rendered with gsplat on a GPU.
- **Steps 2, 3, 5 and 6** run on a GPU. They repeat exactly on the same GPU type and software.
