# Benchmark construction

The benchmark files (input images, captions, expectations, background descriptions and reference views) are released in the dataset repository. One construction step, the familiarity test, is given here as a script, so it can be applied to new images.

| Script | Step | Reads | Writes |
|---|---|---|---|
| `familiarity.py` | The familiarity test: DINOv2-L distance of an input image to a bank of training-frame embeddings, against the 95th percentile of the same distance for the bank's own frames | the bank (`.npy`, rows × 1024) and the images | per image: distance, percentile, verdict |

## Command

```bash
python benchmark_build/familiarity.py --bank bank.npy --out familiarity.json IMAGE.png [IMAGE.png ...]
```

The familiarity bank holds one DINOv2-L CLS embedding per training video or scene of the five models, 526,657 rows for the paper. An image counts as unfamiliar when its mean cosine distance to its 10 nearest bank rows is above the 95th percentile of that distance over 8,000 randomly drawn bank rows, each scored with its own row left out. The bank is not part of the release. The dataset lists the percentile of each of the 20 unfamiliar input images.

`familiarity.py` needs `torch`, `transformers` and `numpy`, and runs on a CPU.

## Familiar objects and the Truck from their datasets

`fetch_frames.py` rebuilds the input images and reference views of the 20 familiar objects from DL3DV, and those of OOD_Truck from Tanks and Temples. It reads `benchmark/source_frames.csv`, which has one row per file.

| Column | Content |
|---|---|
| `object`, `role` | the object and the file: `input`, `input_960x540`, `az045`, `az090`, `az135` or `az180` |
| `dataset`, `release`, `subset`, `scene` | DL3DV-ALL-960P with the subset folder and scene ID, or the Tanks and Temples Truck image set |
| `source_file` | the frame inside the scene, for example `images_4/frame_00040.png` or `000118.jpg` |
| `transform` | what is done to the frame (next table) |
| `target`, `md5`, `rgb_md5` | the file written in `benchmark/`, its md5, and the md5 of its decoded RGB pixels (PNG files only) |

| Transform | Meaning |
|---|---|
| `none` | the frame file, unchanged |
| `png` | decoded to 8-bit RGB and written as PNG |
| `mirror, png` | mirrored left to right, then written as PNG |
| `resize 960x540 lanczos, png` | resized to 960 × 540 with Pillow's Lanczos filter, then written as PNG |
| `lossless jpeg mirror` | mirrored left to right inside the JPEG data: the coefficient blocks of each row are reversed and the quantisation tables are kept, so no pixel is decoded and encoded again |

```bash
python benchmark_build/fetch_frames.py --dl3dv DL3DV_DIR --tanks-and-temples TT_DIR --out benchmark
```

- `DL3DV_DIR` holds the 20 scenes of the CSV from DL3DV-ALL-960P (`DL3DV/DL3DV-ALL-960P` on Hugging Face, after accepting the DL3DV terms of use). Each scene is its zip as released, `<subset>/<scene>.zip`, or the unpacked folder `<scene>/images_4/`.
- `TT_DIR` holds the Truck image set of the Tanks and Temples training data (`Truck.zip`, 251 JPEG frames of 1920 × 1080), zipped or unpacked.

The script writes the 126 files and checks each one against its md5. It needs only Pillow and runs on a CPU in under a minute.

- PNG files are written by Pillow with its default settings and without metadata. Pillow 7 to 12 write the same bytes. If another PNG encoder writes other bytes, the script compares the decoded pixels with `rgb_md5` and lists those files.
- The 960 × 540 copy of OOD_Truck is made from a decoded JPEG frame. It matches only with a Pillow built on libjpeg-turbo, as Pillow's own wheels are.
- The input image of OOD_Truck, `inputs/OOD_Truck.png`, is the JPEG frame unchanged, under the name the models read. Image libraries detect the format from the content. Its reference views are JPEG files, `az045.jpg` to `az180.jpg`.
