# Long-range monocular UAV ranging

Prepare real UAV photographs, object boxes and distance labels from two original releases in a consistent directory layout. The per-object range task asks how far the observed UAV is from a single camera. All examples use training-source records. This repository covers **data preparation**. It contains no trained detector, new range model or accuracy result.

| Source | What the starter prepares | Distance reference | Intended use |
|---|---:|---|---|
| [AntiUAV3D-real](https://huggingface.co/datasets/stanginch/AntiUAV3D) | 103 photographs from 19 sequence IDs | Camera-centre slant range computed from XYZ in metres, with intrinsics | Primary long-range development |
| [Ruseno V1](https://doi.org/10.23642/USN.29819858) | 297 photographs from two sites | Source distance folder in metres, 4–75 m | Separate short-range comparison |

The starter checks that the pipeline works. Its 21 AntiUAV3D photographs at 200–300 m are too few for a method comparison. Use the full annotation catalog to plan sampling. Report each source separately.

## Quick start

Run these commands inside `long-range-uav-ranging` on Linux or macOS. The documented environment uses Python 3.12 and Pillow. No GPU or detector installation is necessary.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh
```

This downloads from the publishers, creates `data/starter`, checks every image and label and runs the tests. Allow about 1 GB of free disk space for the starter, cache and temporary test copies. The original AntiUAV3D ZIP is about 25 GB. Only the training metadata, compressed image index and selected images are retrieved via HTTP ranges. Ruseno provides a single 258 MB ZIP. Leave `.cache` in place to reuse verified downloads.

To check a completed bundle offline or reproduce into a fresh folder, use the corresponding command.

```bash
python -m uavrange verify data/starter
bash reproduce.sh data/repeat
```

The software refuses to overwrite a bundle. If a connection fails, rerun the same preparation command. Verified AntiUAV3D members are cached individually. A checksum mismatch stops the run. Move the affected cache entry aside before retrieving it again.

## Choose the data you need

**Get all 6,911 long-range records without downloading images.** This CSV includes camera XYZ, pixel boxes, per-frame calibration and relative image paths. Omit `--band long` for all 81,831 released training annotations.

```bash
python -m uavrange catalog --band long --out data/long.csv
```

**Build a larger long-range subset.** The following takes up to 20 images per eligible sequence. It holds out one sequence for development. Replace the ID with the groups chosen for your study.

```bash
python -m uavrange prepare --source antiuav3d --band long --per-cell 20 \
  --val-group train_seq_0013 --out data/long-development
```

**Prepare all 6,911 long-range images from the original local archive.** Use the unchanged ZIP or an extracted root containing `train/data_info.json` and `trainval/images`. Omitting `--anti-local` enables online retrieval. For many thousands of frames prefer a local source. The remote loader makes a separate request per uncached image.

```bash
python -m uavrange prepare --source antiuav3d --band long --per-cell 0 \
  --anti-local /path/to/AntiUAV3D.zip --out data/long-all
```

**Prepare only Ruseno.** Omit `--ruseno-zip` to download from DataverseNO.

```bash
python -m uavrange prepare --source ruseno \
  --ruseno-zip /path/to/Dataset-of-Drone-Distance-Estimation.zip --out data/short
```

## Read the output

Each source has its own directory, for example `data/starter/antiuav3d/`. Each row represents one target. Join tables on `id` and resolve the image path relative to the source directory.

| File | Contents |
|---|---|
| `inputs.csv` | Image ID, partition, relative path, SHA-256, image dimensions and available camera intrinsics |
| `ground_truth.csv` | Source keys, group, model, original pixel box, short side, XYZ and source-specific distance fields |
| `images/{train,val}/` | Original JPEG bytes with unique filenames |
| `labels/{train,val}/` | One YOLO-format row per image, class 0 for UAV followed by normalized centre x, centre y, width, height |
| `data.yaml` | Detector dataset configuration when a validation group is requested for that source |
| Parent `summary.json` and `checksums.sha256` | Selection rules, source identities, counts, and per-file checksums |

Blank fields indicate unavailable measurements. Use `slant_m` for AntiUAV3D and `reported_distance_m` for Ruseno. Camera-axis depth is `z_m`. Keep reference boxes, distance, model annotations and XYZ out of automatic inference. The ID, partition, filename and hash are lookup keys only. Training or evaluation software may generate cache files. Work on a copy so the verified original remains unchanged.

## Sampling and evaluation boundaries

* By default the converter selects up to three frames in each occupied AntiUAV3D sequence and 100 m slant-range interval. It sorts the frame identifiers and takes the middle observation from each of equally spaced portions of the list. The sample deliberately changes the range distribution. `--per-cell 0` retains every eligible record. `--band long` means 200 ≤ range < 300 m. Both switches affect AntiUAV3D only.
* The starter uses `train_seq_0013` and `Vestfold` as **illustrative development holdouts**. With the Python CLI, no group is held out unless specified. Repeat `--val-group` to hold out several groups. The original source split is always recorded. No official test split is created or scored.
* A recording ID is a grouping key, not evidence of an independent flight. Ruseno groups by site, where aircraft and site are confounded. No shared long-range score across these two sources is justified.
* The verifier checks exact-byte duplicates, image dimensions, label alignment, box round trips to within 0.000001 pixel, group membership, calibration conventions, slant range, summary counts and the output ledger. It cannot detect every near-duplicate or establish physical ground truth.

See [source provenance and exclusions](docs/SOURCES.md) and [release validation](docs/VALIDATION.md). The download code and documentation can be used independently of any model. Keep original datasets and generated bundles out of Git.
