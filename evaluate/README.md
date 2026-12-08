# Evaluation

One command grades generated orbit videos:

```bash
python -m evaluate.run --videos videos.csv --out results/eval
```

## Inputs

`videos.csv` has one row per video.

| Column | Meaning |
|---|---|
| `video` | The generated video |
| `object` | The benchmark object, such as `OOD_Truck` |
| `model` | The model's name. GEN3C, Uni3C, RealCam-I2V, SANA-WM and SolarWM have the settings below. |
| `seed` | The seed of the video |
| `guidance` | `none` (the default) or `3d` |
| `commanded`, `frames`, `never` | Optional corrections after the check by eye, described below |

The benchmark folder (`--benchmark`, by default `benchmark/`) holds four parts:
- `objects.json` gives each object's group, familiar or unfamiliar.
- `expectations.json` gives the expectation of each object at each angle.
- `backgrounds.json` gives the background description of each object.
- `references/<object>/az045.png` to `az180.png` are the reference views.

## Steps

| Step | Code | What it does |
|---|---|---|
| Camera | `camera.py` | Pi3X estimates the camera pose of every frame, and the turn of each frame is measured from the first frame. |
| Views | `frames.py` | Each view at 45°, 90°, 135° and 180° is the first frame at which the camera reaches the angle. It is saved as a PNG with its long side capped at 960 pixels. |
| Grading | `judge.py` | Qwen3.8-27B grades each view with RVF against its reference view, and with EVF against its expectation and the background description. |
| Scores | `run.py` | `OUT/scores.csv` gets one row per view, with the columns of the released `scores.csv`. The judge's answers are kept in `OUT/<guidance>/<model>/s<seed>/<object>/answers.json`. |

`--steps camera,views` stops before grading, so that the views can be checked first.

## Checking the unreached views

A view the camera never reaches scores 0. The command lists these views, and each one should be checked by eye.
- If the camera truly stops short of the angle, the view stays unreached.
- If the pose estimator fails instead, as in space and sky scenes, the view is the frame at which the commanded trajectory reaches the angle. Its angles go in the `commanded` column, such as `135 180`.
- A clearly wrong estimate is corrected by giving the frame in the `frames` column, such as `90=31`, or by marking the view as never reached in the `never` column.

## Settings per model

| Model | Graded part of each frame | Frames given to Pi3X |
|---|---|---|
| GEN3C | The last 1280 columns, the generated view | Every frame |
| SANA-WM | The whole frame | Every 6th frame, 81 of its 480 |
| Uni3C, RealCam-I2V, SolarWM | The whole frame | Every frame |

Other models use the whole frame and every frame, unless `--crop` and `--stride` say otherwise.

## Grading views that are already cut

```bash
python -m evaluate.run --views views.csv --out results/regrade --compare results/scores.csv
```

`views.csv` has the columns `views`, `object`, `model`, `seed` and `guidance`. Each `views` folder holds `az045.png` to `az180.png`, and a missing file is an unreached view. `--compare` reports how many of the new scores equal those of another scores file.

## The familiarity gap

```bash
python -m evaluate.gap results/eval/scores.csv
```

For each model in the scores file, the command prints the mean score of the familiar and of the unfamiliar objects on RVF and EVF, and the gap between them, as in Sec. 4 of the paper.
- Only the videos without guidance count.
- A video's score is the mean of its four views, and an object's score is the mean of its videos over all seeds.
- The gap is the mean of the familiar objects minus that of the unfamiliar ones. Its p-value is the one-sided bootstrap over objects with 200,000 resamples.
- A video that lacks a view or a score is left out and listed. `--model` keeps one model, and can be repeated.

On the released `results/scores.csv`, the command prints the gap of each of the five models, as in the paper. The familiar objects come from DL3DV, so the gap measures familiarity for a model whose camera-control training data includes DL3DV.

## Software

- **Camera.** The Pi3 code at commit `9fa3ddb3` (https://github.com/yyfz/Pi3), importable as `pi3`, with the `yyfz233/Pi3X` weights.
- **Judge.** Qwen3.8-27B in bf16 needs about 58 GB of GPU memory. Our runs used torch 2.5.1 with CUDA 12.1, transformers 5.14.0.dev0 at commit `498d6e98`, accelerate 1.14.0 and Pillow 12.3.0, on two RTX A6000 GPUs.

## Reproducibility

The released code was checked against the files behind the paper's scores.
- **Camera.** Run again on the same GPU type, Pi3X gives the same camera poses.
- **Views.** Given the paper's camera curves and its corrections, `run.py` cuts the paper's graded views byte for byte. Both of imageio's video readers, pyav and ffmpeg, give the same frames.
- **Judge.** We graded 10 of the paper's videos again, 36 views and 108 judge calls, with the software and GPU type above. Every answer repeated word for word, so every score repeated.
