# Training-free 3D guidance

The guidance synthesizes the unseen views of the object, lifts them to a 3D asset, and uses that asset to condition each model (Sec. 5). It is applied to the flagged failure cases: a video is flagged when at least two of its four views either score 2 or less out of 8 on EVF or are never reached by the camera (`flag.py`).

## Folders

| Folder | What it holds |
|---|---|
| `flag.py` | Which videos receive guidance |
| `common/` | The steps every model shares, from the input image to the 3D asset (cut-out, synthesized views, object crops, lifting), and the helpers the model folders import |
| `gen3c/` | GEN3C: the asset in its 3D cache and in its latents, 19 of 35 denoising steps |
| `uni3c/` | Uni3C: the asset in its point cloud and in its latents, 30 of 40 steps |
| `sana_wm/` | SANA-WM: the guide in its latents, 52 of 60 steps |
| `solarwm/` | SolarWM: the guide in its latents, 3 of 4 steps |
| `realcam_i2v/` | RealCam-I2V: the guide as its scene preview, 20 of 50 steps |

Each model folder has a README with its stages and commands, and a `videos.json` that lists every guided video of the paper with its inputs and options.

## Data

The inputs are in the `guidance_assets/` folder of the dataset repository. Paths in the `videos.json` files are relative to it.
- `assets/<object>/`: the 3D asset of each object (`asset.ply`, TRELLIS's 3D Gaussians) and its synthesized views at 90° and 180°. SANA-WM's auto-rickshaw used a second asset file, `asset_2.ply`.
- `<model>/...`: each model's own inputs, listed in its README.
- `scenes/<object>/`: the object-free images and scene captions shared by the own-scene steps.
- `big-lama.pt`: LaMa (big-lama) as TorchScript.

The input image and the caption of each object come from the benchmark.

## Familiar objects and the Truck

Files that would hold the pixels of their input images are released without them, and rebuilt from the input image in `benchmark/inputs/`:
- GEN3C's 3D cache and Uni3C's point cloud come without the input image's colours (stage 0 in `gen3c/` and `uni3c/`);
- object-free images come as their erase regions (`common/object_free.py`).

The rebuilt files equal ours bit for bit, except Uni3C's conditioning video, whose video encoding can round differently from machine to machine.

## Reproducibility

The released code was checked against the paper's files. Every step that runs on a CPU gives them bit for bit. Re-run on a GPU, it gives the same guided videos for Uni3C, SolarWM and RealCam-I2V and the same stage-1 latents for SANA-WM. GEN3C's sampling does not repeat exactly on a GPU: two runs of the same command differ by about 1.9 grey levels on average, with our original script as well.
