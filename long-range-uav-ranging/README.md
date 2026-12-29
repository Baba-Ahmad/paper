# Long-range UAV positioning from one ground camera

Prepare real photographs with two linked reference measurements for each UAV. The position is the annotated **camera-relative 3D centre (X, Y, Z) in metres**. The slant range is the Euclidean distance from the camera to that same centre. The default interval is **200 ≤ range < 300 m**.

[AntiUAV3D-real](https://huggingface.co/datasets/stanginch/AntiUAV3D) supplies the 200–300 m benchmark. A separate [MAV6D indoor control](#indoor-control) uses the same output fields for close-range experiments. The AntiUAV3D public training annotations contain **6,911 eligible observations from seven recording IDs**. The workflow exports images paired with YOLO labels, per-frame calibration and separate reference tables. It does not train a model.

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

## Indoor control

Use this optional command to study bounding-box changes on **135 real Phantom 4 images at 1.70–5.26 m**. It keeps 100 images for training and 35 for development across two held-out sequences. All seven sequences come from the authors' training list. The sample is for development only. Keep its results separate from the 200–300 m results.

```bash
python -m uavrange mav6d --out data/indoor --val-group 03_0301 --val-group 03_0310
python -m uavrange verify data/indoor
```

The command requests the selected files from [Westlake University](https://westlakeu-my.sharepoint.com/:f:/g/personal/zhao_lab_westlake_edu_cn/EkrnS8qa6tpLmjUKE5xJ6FkBLQTdV2NFWDYU5LlF0Lbfeg?e=pTbvFf). If SharePoint requires browser access, add `--local /path/to/MAV6D` pointing to the folder containing `util.py` and `phantom4/`. Preserve the [listed source paths](uavrange/mav6d.sha256) and original bytes. Downloads are checked before caching. Omitting both holdouts puts all images in training.

Read `data/indoor/mav6d/inputs.csv` and `ground_truth.csv` as above. For these original distorted JPEGs, also read the five OpenCV distortion coefficients from `summary.json` under `sources.mav6d.distortion_k1_k2_p1_p2_k3`. The reference is the centre of the authors' model cuboid. Its projected corners determine the 2D box. See [geometry and exclusions](docs/SOURCES.md#mav6d-indoor-control).

## Compare the same images before and after box refinement

First create a blank CSV from the development IDs. Use either `data/long-xyz` or `data/indoor` as the bundle.

```bash
python -m uavrange compare data/long-xyz --template --out predictions.csv
```

Have the inference pipeline produce two copies, `raw.csv` and `refined.csv`. Keep the detector, candidate selection, range estimator, camera information and image IDs fixed. Run the estimator once with the original detection and again with the refined box, including recropping where applicable. Choose any candidate or fallback without consulting the reference. Fit corrections using training data only.

Each CSV must contain `id,xmin_px,ymin_px,xmax_px,ymax_px,slant_m`. Give one row per development ID with the final box in original image pixels and a positive predicted distance in metres. Leave all five numeric fields blank if the pipeline cannot return a box and range. Keep missing rows in the file. A fallback to the original prediction should retain its values.

```bash
python -m uavrange compare data/long-xyz --raw raw.csv --refined refined.csv --out comparison.json
```

The report counts available predictions separately for each method. Mean box IoU, range MAE and RMSE are evaluated on the intersection, with no IoU threshold. For `refined_minus_raw`, negative errors and positive IoU changes favour refinement. Check availability alongside these changes. Zero paired observations yield counts only. Results include 50 m bands, short sides below or at least 16 pixels and individual recordings. `better_iou_worse_range` counts frames where overlap improved but absolute range error grew. These are frame averages on development data. Repeated frames from a single recording are correlated.

## Measurement and split rules

* X points right, Y down, Z forward in the camera frame. Optical depth is Z. Compute slant range as `sqrt(X² + Y² + Z²)`. Ground-referenced coordinates require a separate surveyed camera transform.
* For AntiUAV3D, project the reference centre as `u = fx × X / Z + cx` and `v = fy × Y / Z + cy`. The verifier checks that it lies inside the supplied box and preserves it separately from the box midpoint. Agreement is an internal consistency check because the authors generated the boxes from projected 3D cuboids.
* The starter samples 20 frame IDs from each eligible recording. Within each recording and 100 m interval, frames are sorted by identifier and sampled at equally spaced positions. For the starter only, holding out 0006 and 0022 places both aircraft types and sub-16-pixel targets on each side of the split. These IDs are illustrative development groups. The sample changes the original range distribution.
* Only the publisher's training partition is eligible. No official test data are used. Recording IDs do not establish independent flights. The small sample is for pipeline verification, with no accuracy or generalization claim.

See [provenance](docs/SOURCES.md) and [validation results](docs/VALIDATION.md) for the evidence, limitations and reproduction hashes. This repository stores preparation and comparison code, source checksums, tests and aggregate counts. The source images and per-frame labels are retrieved locally.
