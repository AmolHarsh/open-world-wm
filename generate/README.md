# Unguided videos of the five models

Each model receives the input image, its caption and a commanded 360° orbit: a circle around a point straight ahead of the input camera. The camera starts at the input view, moves to its right and always looks at that point. The wrappers here call each model's released inference code unchanged with the settings of the paper (supplement, Table S1).

| Model | Wrapper | Trajectory | Video | Sampling | Seeds |
|---|---|---|---|---|---|
| GEN3C | `gen3c.py` | 121 poses, 3.0° apart, radius = median MoGe depth of the input image (made by the wrapper) | 121 frames, 24 fps, 1280 × 704 | 35 steps, guidance 1 | 1, 101 |
| Uni3C | `uni3c.py` | Uni3C's own orbit preset: 81 frames, radius = median Depth Pro depth of the object | 81 frames, 16 fps, Uni3C's size for the input image's aspect ratio (800 × 448 for 16:9; 752 × 480 for the auto-rickshaw, 688 × 528 for the jet ski) | 40 steps, guidance 5 | 1024, 1124 |
| RealCam-I2V | `realcam_i2v.py` | `trajectory.py --model realcam_i2v`: 81 poses 4.44° apart, radius 7.0 | 81 frames, 16 fps, 1360 × 768 | 50 steps, guidance 5 (text), 1 (camera) | 1234, 1334 |
| SANA-WM | `sana_wm.py` | `trajectory.py --model sana_wm`: 481 poses 0.75° apart, radius 7.026 | 480 frames, 16 fps, 1280 × 704 | 60 steps, guidance 5, 3 refiner steps | 42, 142 |
| SolarWM | `solarwm.py` | `trajectory.py --model solarwm`: 81 poses 4.5° apart, radius 7.026 | 81 frames, 16 fps, 864 × 480 | 4 steps | per object, `solarwm_seeds.json` |

The second seed adds 100 to the first. SANA-WM, SolarWM and RealCam-I2V read the 960 × 540 copy of each input image; GEN3C and Uni3C read the input image at its own size.

## Commands

```bash
python -m generate.trajectory --model realcam_i2v --out orbit360_81.txt
python -m generate.trajectory --model sana_wm --out orbit481.npy
python -m generate.trajectory --model solarwm --out orbit81.npy

python -m generate.gen3c --gen3c GEN3C_DIR --checkpoints GEN3C_CHECKPOINTS --image INPUT.png --caption CAPTION.txt --out-dir OUT --name OBJECT_ID --seed 1
python -m generate.uni3c --uni3c UNI3C_DIR --image INPUT.png --caption CAPTION.txt --out-dir OUT --seed 1024
python -m generate.realcam_i2v --realcam REALCAM_DIR --image INPUT_960x540.png --caption CAPTION.txt --camera orbit360_81.txt --out-dir OUT --name OBJECT_ID --seed 1234
python -m generate.sana_wm --sana SANA_DIR --image INPUT_960x540.png --caption CAPTION.txt --poses orbit481.npy --out-dir OUT --name OBJECT_ID --seed 42
python -m generate.solarwm --solarwm SOLARWM_DIR --base SolarWM-5B-base --checkpoint SolarWM-5B-sgf-stage2-81f --image INPUT_960x540.png --caption CAPTION.txt --poses orbit81.npy --name OBJECT_ID --seed SEED --out-dir OUT
```

GEN3C writes the rendered preview and the generated video side by side; only the generated half (the right 1280 columns) is graded. GEN3C runs with foreground masking on, its guardrail off and its prompt upsampler off, so the caption reaches the model as written.

## Requirements

Each wrapper needs the model's own released checkout, environment and weights, installed as its repository describes: GEN3C, Uni3C, RealCam-I2V, SANA-WM (in the Sana repository) and SolarWM. `trajectory.py` needs only NumPy.
