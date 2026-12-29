# Long-range UAV positioning from one ground camera

Prepare real photographs with two linked reference measurements for each UAV. The position is the annotated **camera-relative 3D centre (X, Y, Z) in metres**. The slant range is the Euclidean distance from the camera to that same centre. The default interval is **200 ≤ range < 300 m**.

[AntiUAV3D-real](https://huggingface.co/datasets/stanginch/AntiUAV3D) is the only source in this release. Its public training annotations contain **6,911 eligible observations from seven recording IDs**. The workflow exports images paired with YOLO labels, per-frame calibration and separate reference tables. It does not train a model.

| Dataset view | Observations | What is prepared |
|---|---:|---|
| Verified starter | 140 | 100 training and 40 development images with annotations |
| Long-range catalog | 6,911 | All eligible rows, including 6,311 M4E and 600 M400, without image downloads |
| Long-range image export | 6,911 requested | Optional full preparation from the same catalog |
| All-distance catalog | 81,831 | Optional controls with the same XYZ and calibration requirements |

## Reproduce the starter

From this folder on Linux or macOS, use Python 3.12 and an internet connection. No GPU is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh
```

The script retrieves only selected members of the pinned release, creates `data/long-xyz`, verifies all files and runs the tests. Allow approximately 1 GB of free space for the starter, reusable cache and test copies. Preserve `.cache/` for repeat runs. Preparation refuses to overwrite prior outputs. To check the bundle offline or reproduce into a new location, use the corresponding command.

```bash
python -m uavrange verify data/long-xyz
bash reproduce.sh data/long-xyz-repeat
```

## Get the full reference table

The first command produces all 6,911 long-range training rows. The second includes the other distances for controlled comparisons. Neither command requests an image.

```bash
python -m uavrange catalog --out data/long-xyz.csv
python -m uavrange catalog --band all --out data/all-xyz.csv
```

## Prepare more images

To retrieve every eligible image, set the sampling cap to zero. A copy of the original ZIP or its extracted directory is preferable for bulk use. Point `--anti-local` to the ZIP or to the directory containing `train/data_info.json` and `trainval/images`. Omitting this option enables network retrieval with one request per uncached image.

```bash
python -m uavrange prepare --anti-local /path/to/AntiUAV3D.zip \
  --band long --per-cell 0 --out data/long-all
```

A fresh CLI preparation keeps all selected images in training unless you specify `--val-group`. The starter command below illustrates two development groups. Run it in place of the shell script if you only want the data.

```bash
python -m uavrange prepare --out data/long-xyz \
  --val-group train_seq_0006 --val-group train_seq_0022
```

## Work with the data

The starter tables live in `data/long-xyz/antiuav3d/`. Join them on `id`. Paths in the image manifest are relative to that directory.

| File | Fields and purpose |
|---|---|
| `inputs.csv` | Image path, key, partition, SHA-256, resolution and per-frame fx, fy, cx, cy in pixels |
| `ground_truth.csv` | Recording and frame IDs, model, original reference box, short side, X, Y, Z, slant range and projected 3D centre |
| `images/{train,val}/` | Original JPEG bytes renamed by unique key |
| `labels/{train,val}/` | YOLO annotations with class 0 for UAV and normalized centre, width and height |
| `data.yaml` | YOLO configuration, written only for a grouped development split |
| Parent `summary.json` and `checksums.sha256` | Source version, selected counts, full training counts and integrity ledger |

Images and intrinsics are the inference inputs. Use identifiers, file paths and partition labels for lookup only. Keep reference coordinates, projected centres, distance, aircraft labels and boxes out of automatic inference. Work on a copy for detector training because generated cache files invalidate the original ledger.

## Measurement and split rules

* X points right, Y down, Z forward in the camera frame. Optical depth is Z. Compute slant range as `sqrt(X² + Y² + Z²)`. Ground-referenced coordinates require a separate surveyed camera transform.
* Project the reference centre as `u = fx × X / Z + cx` and `v = fy × Y / Z + cy`. The verifier checks that it lies inside the supplied box and preserves it separately from the box midpoint. Agreement is an internal consistency check because the authors generated the boxes from projected 3D cuboids.
* The starter samples 20 frame IDs from each eligible recording. Within each recording and 100 m interval, frames are sorted by identifier and sampled at equally spaced positions. For the starter only, holding out 0006 and 0022 places both aircraft types and sub-16-pixel targets on each side of the split. These IDs are illustrative development groups. The sample changes the original range distribution.
* Only the publisher's training partition is eligible. No official test data are used. Recording IDs do not establish independent flights. The small sample is for pipeline verification, with no accuracy or generalization claim.

See [provenance](docs/SOURCES.md) and [validation results](docs/VALIDATION.md) for the evidence, limitations and reproduction hashes. This repository stores preparation code, tests and aggregate counts. The source images and per-frame labels are retrieved locally.
