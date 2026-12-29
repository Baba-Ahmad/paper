# Validation of long-range XYZ and distance labels

Prepared on 29 December 2026 with Python 3.12.16, Pillow 13.0.0 and Linux. The [starter summary](starter.json) records the release, selected recordings, range distribution and grouping. This validates data preparation. No model was trained or scored.

## Training annotations

Only the AntiUAV3D-real training annotations and selected training images were used. The catalog checks metric XYZ, positive optical depth, a calibrated pinhole matrix and the position of the projected centre inside the source box. Slant range is computed from the three coordinates. It is not a separate sensor reading.

| Camera-to-centre slant range | Training records |
|---|---:|
| 0 to below 100 m | 31,881 |
| 100 to below 200 m | 43,038 |
| 200 to below 300 m | 6,911 |
| 300 to below 400 m | 1 |
| Total | 81,831 |

The selected band has 6,311 M4E and 600 M400 records across seven recording IDs. Of the 1,720 boxes with a short side below 16 pixels, 584 are from recording 0004 and 1,136 from 0006. Aircraft, recording conditions, range and pixel size cannot be treated as independent factors. One reference centre lies at approximately 300.001807 m. Filtering by Z instead would select 6,912 records.

All 6,911 long-range catalog entries were checked against the original XYZ, box and intrinsics. Recomputing slant range directly from the original vectors agreed to within 1e-10 m. The keys and aircraft labels also matched a prior annotation census. These comparisons check the conversion of the same underlying reference. They cannot establish the physical accuracy of the source labels.

## Verified sample

| Partition | Recording IDs | M4E | M400 | Total | Short side below 16 px |
|---|---|---:|---:|---:|---:|
| Training | 0004, 0008, 0013, 0015, 0021 | 80 | 20 | 100 | 19 |
| Development | 0006, 0022 | 20 | 20 | 40 | 20 |
| Total | 7 IDs | 100 | 40 | 140 | 39 |

The 140 selected JPEGs have unique SHA-256 values. Their camera-to-centre distances range from 200.954 to 298.631 m. They contain 20 observations per recording. These are development partitions within the official training set. They do not guarantee independence of physical flights. The image checks cover this sample only. The remaining catalog entries have been checked at annotation level.

## Reproduction

1. Retrieve the pinned training JSON, image index and required JPEG members. Check source hashes and archive member integrity. No official test annotations or images were requested.
2. Run [the starter procedure](../README.md#reproduce-the-starter) with the downloaded files in the cache. All 19 tests passed, including the three tests that use the real cached release.
3. Prepare a second directory from the same cache. The two checksums.sha256 files were byte-identical. All 284 checks passed for each preparation, covering 140 JPEGs, 140 YOLO labels, two CSVs, the YOLO configuration and the summary.
4. Use the [catalog commands](../README.md#get-the-full-reference-table) for the two annotation-only files. Compare hashes before opening the CSVs with any program that might round coordinates or change line endings.

| File | SHA-256 |
|---|---|
| Original train/data_info.json | b24a69378a895f7ff3e9a4f2a2e8f9660447bdb76a68a12320713ce21da19f50 |
| long-xyz.csv | 598bd7ae4f785cc5e817d2acd89bc5f05f0555d5c63a8b6972e0f70bd4a2f178 |
| all-xyz.csv | fa7dd5261f01951f0fa1adbd29f96efcad230d397b999e87f231078b524dfb03 |
| Starter checksums.sha256 | b9fed31657275eedfe9878eab99cfa4877691d13814882ca4b319bfc731bfcde |

## Indoor control and paired evaluation

Using the [documented holdouts](../README.md#indoor-control), two local preparations returned identical ledgers covering 274 files. The sample contains 135 unique JPEG hashes across seven training sequence IDs. Of 140 candidates, five projected boxes in 03/0301 extended outside the frame. The accepted camera-to-cuboid-centre distances span 1.705–5.262 m. For 20 frames of 01/0130, all nine projected points agreed with the released normalized keypoints within 0.002 pixels per axis. The split has 100 training and 35 development images.

The local check used Python 3.12 with Pillow 12.0.0 and previously downloaded publisher files. The SharePoint download route was not tested against the live service in this run. Run `MAV6D_ROOT=/path/to/MAV6D python -m unittest discover -s tests -v` for the optional integration test. The source manifest SHA-256 is `9ce0ab6078f6d8c14319133e5b3581f0f6800b1337e87c60241b8de9c412a0b1`. The Linux ledger SHA-256 is `ca1eca39b9c880dcfa95c437aced7d56dc62efcfac102e2c9dec4805f3dcf0f7`.

The AntiUAV3D long catalog was regenerated from the pinned training metadata and matched the hash above. The comparison command was exercised on the indoor control and a separate 21-image AntiUAV3D training sample using deliberately offset predictions and missing rows. These are arithmetic checks only. No detector, box correction method or range estimator was trained or evaluated in this check.

## Checking an alternative source

The [SRCF-UAV velocity-v2 annotations](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/tree/d1df7ac95ce3293db01e1ff6f42042c516c816ea/annotations/velocity-v2) were screened separately. The training camera keyframes have identity ego poses in the archived coordinates. A rotation of the camera axes preserves distance. Using the archived centre and camera translations gave a maximum of 18.863 m across 15,527 training camera keyframes. This release does not supply the required long-range observations in that partition. The check requires only the original annotation ZIP in the working directory.

```python
import hashlib
import json
import math
import zipfile
from pathlib import Path

path = Path("SRCF-UAV-nuscenes-velocity-v2.zip")
assert hashlib.sha256(path.read_bytes()).hexdigest() == (
    "a86a29c6a8aaf76e6335305a1d021754d2b8bba678d55120d551d0a944da587d"
)
with zipfile.ZipFile(path) as archive:
    train = set(json.loads(archive.read("srcf_uav_trainval.json"))["train"])
    def table(name):
        return json.loads(archive.read("full/" + name + ".json"))

    aircraft = {r["sample_token"]: r["translation"] for r in table("sample_annotation")
                if r["sample_token"] in train}
    cameras = {r["token"]: r["translation"] for r in table("calibrated_sensor")
               if r["camera_intrinsic"]}
    frames = [r for r in table("sample_data") if r["is_key_frame"]
              and r["sample_token"] in train and r["calibrated_sensor_token"] in cameras]
    poses = {r["token"]: r for r in table("ego_pose")}
    for r in frames:
        pose = poses[r["ego_pose_token"]]
        assert pose["translation"] == [0, 0, 0] and pose["rotation"] == [1, 0, 0, 0]
    ranges = [math.dist(aircraft[r["sample_token"]], cameras[r["calibrated_sensor_token"]])
              for r in frames]
print(len(ranges), max(ranges))
```
