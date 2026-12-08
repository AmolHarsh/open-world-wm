# Towards Open-World Video World Models: A Benchmark for Scene and Object Consistency and Training-Free 3D Guidance

Amol Harsh<sup>1</sup>, Jean Lahoud<sup>1</sup>, Rao Muhammad Anwer<sup>1,2</sup>, Hisham Cholakkal<sup>1</sup>, Vineeth N Balasubramanian<sup>3</sup>, Salman Khan<sup>1,4</sup>, Fahad Shahbaz Khan<sup>1,5</sup>

<sup>1</sup>Mohamed bin Zayed University of Artificial Intelligence, <sup>2</sup>Aalto University, <sup>3</sup>Microsoft Research India, <sup>4</sup>Australian National University, <sup>5</sup>Linköping University

**[Project page](https://amolharsh.github.io/open-world-wm/) · [Dataset](https://huggingface.co/datasets/amolharsh/OpenWorldWM_Dataset)**

Video world models are increasingly explored as simulators for robotics, autonomous driving, and content creation. They must generate plausible scene appearances from previously unseen viewpoints, while preserving the identity of objects as the camera moves.

This benchmark pairs familiar objects, drawn from the training data of every model we test, with unfamiliar objects whose input images we verify to be far from the models' camera-control training data. Each model orbits the camera 360° around the object from a single input image and caption. The generated views are evaluated with two complementary metrics:
- **Reference-View Fidelity (RVF)** compares generated views against ground-truth images.
- **Expected-View Fidelity (EVF)** assesses consistency against predefined expectations without requiring ground-truth references.

Across five open-weight models, the background is preserved in 90% of reached views but the object in only 38%. Familiar objects outperform unfamiliar ones by 13.9 points on RVF and 16.8 points on EVF.

We further propose a training-free 3D guidance method. It synthesizes the unseen views, lifts them to a 3D asset, and uses that asset to condition each model. On the flagged failure cases, it improves RVF from 26.3 to 59.2 and EVF from 29.9 to 76.4. It also narrows the familiarity gap from 13.9 to 4.8 RVF points and from 16.8 to 2.6 EVF points.

## Contents

| Folder | What it holds |
|---|---|
| `evaluate/` | The evaluation: the one command (`run.py`), camera probe (`camera.py`), choice and cutting of the graded views (`frames.py`), and the RVF and EVF judges with their prompts (`judge.py`, `prompts/`) |
| `paper/` | `main_claims.py` recomputes the paper's main claims from the released scores |
| `generate/` | Wrappers that run the five models on the benchmark, with the camera paths, sizes and seeds of the paper |
| `guidance/` | The training-free 3D guidance: the shared steps from the input image to the 3D asset, and the guidance of each model |
| `benchmark_build/` | The familiarity test that verifies the unfamiliar input images are far from the models' camera-control training data, and `fetch_frames.py`, which rebuilds the DL3DV and Tanks and Temples images of the benchmark |
| `benchmark/` | Where the benchmark data from the dataset repository goes |
| `results/` | Where `scores.csv` from the dataset repository goes |

## Data

The benchmark and the results are in the [dataset repository](https://huggingface.co/datasets/amolharsh/OpenWorldWM_Dataset):
- **The benchmark:** input images, captions, expectations, background descriptions and reference views.
- **The results:** the graded frames and `scores.csv`, one score per graded view.
- **The guidance assets:** the 3D assets used for guidance and each model's guidance inputs (`guidance/README.md`).

Familiar objects come from DL3DV-10K, and the Truck from Tanks and Temples. `benchmark/objects.csv` credits the source of every object and gives its licence.

Download the data into this folder:

```bash
hf download amolharsh/OpenWorldWM_Dataset --repo-type dataset --include "benchmark/*" --include "results/*" --include "guidance_assets/*" --local-dir .
```

The input images and reference views of the familiar objects and the Truck are not in the dataset repository, because the DL3DV and Tanks and Temples terms do not allow sharing them. `benchmark_build/fetch_frames.py` rebuilds these 126 files from your own copies of the two datasets (`benchmark_build/README.md`).

## Install

```bash
pip install -r requirements.txt
```

The camera probe also needs the Pi3 code (https://github.com/yyfz/Pi3, commit `9fa3ddb3`) importable as `pi3`. The judge, Qwen3.8-27B, needs about 58 GB of GPU memory in bf16. `evaluate/README.md` lists the versions of our runs.

## Reproduce the main claims

```bash
python paper/main_claims.py results/scores.csv
```

This prints the familiarity gap (all five models, each model and each angle) and the effect of 3D guidance (Table 3 and Sec. 5).

## Evaluate a model

The model orbits the camera 360° around the object from the input image and caption. One command grades its videos:

```bash
python -m evaluate.run --videos videos.csv --out results/eval
```

`videos.csv` lists each video with its object, model and seed. For each video, the command runs four steps:
1. **Camera.** Pi3X estimates the camera pose of every frame.
2. **Views.** The views at 45°, 90°, 135° and 180° are the first frames at which the camera reaches each angle.
3. **Grading.** The judge grades each view with RVF against its reference view, and with EVF against its expectation and the background description.
4. **Scores.** `results/eval/scores.csv` gets one row per view, with the columns of `results/scores.csv`.

A view the camera never reaches scores 0. The command lists these views so that each one can be checked by eye. A video's score is the mean of its four views. Scores are reported as percentages of each metric's maximum (RVF 16, EVF 8). `evaluate/README.md` gives the options, the settings per model and the software versions.

## Citation

```bibtex
@article{harsh2026openworld,
  title   = {Towards Open-World Video World Models: A Benchmark for Scene and Object Consistency and Training-Free 3D Guidance},
  author  = {Harsh, Amol and Lahoud, Jean and Anwer, Rao Muhammad and Cholakkal, Hisham and Balasubramanian, Vineeth N and Khan, Salman and Khan, Fahad Shahbaz},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

The code in this repository is released under the [Apache License 2.0](LICENSE).
The benchmark data on Hugging Face has its own licence, stated in its dataset card.
