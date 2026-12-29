# Provenance and measurement conventions

## AntiUAV3D-real

Tang et al., [AntiUAV3D, preprint](https://arxiv.org/abs/2612.18553), especially the 3D annotation procedure in Section 3. Use the [public data documentation](https://github.com/stanginch/AntiUAV3D/blob/cce3c9522778a08e70c395655d3084fb3c08d5be/docs/antiuav3d-real/README.md) and [original dataset](https://huggingface.co/datasets/stanginch/AntiUAV3D/tree/0c79a70bf2ce91c357534d9e2966049fad0e10b0) when citing or downloading.

* Release revision `0c79a70bf2ce91c357534d9e2966049fad0e10b0`. Only `train/data_info.json` and JPEGs identified by its training keys are eligible. The publisher stores these JPEGs in the shared `trainval/images` directory. No validation, combined trainval, or test annotations are loaded. The shared ZIP image directory contains filenames from both training and validation. Image access is restricted to verified training keys.
* The loader selects compressed members with HTTP byte ranges. It checks the image directory SHA-256, member names, lengths, ZIP CRCs, the training JSON SHA-256 and training membership. The extracted-directory fallback verifies the training JSON, names and decoded image dimensions. It cannot verify a local JPEG against the archive CRC without the archive. Prefer the pinned remote source or original ZIP for a first reproduction.
* Original camera axes point right, down and forward. The optical depth is Z. The slant range in metres is the Euclidean norm of the annotated camera-relative centre (X,Y,Z). The per-frame intrinsic matrix is stored as fx, fy, cx, cy in pixels. The converter accepts only standard zero-skew matrices for this release.
* The authors projected oriented 3D cuboids using camera and flight records and inspected the projections. Reference boxes and centre coordinates therefore share a geometric source. A box score measures agreement with those annotations. It cannot independently certify visible silhouette boundaries or physical ranging accuracy.
* The public identifiers are anonymized. A sequence holdout is evidence of separation by those IDs only. No independent-flight, camera-disjoint or blind-test claim follows. Training membership in upstream pretrained checkpoints must be assessed separately.

## Ruseno

Neno Ruseno, [Dataset of Drone Distance Estimation, DataverseNO V1](https://doi.org/10.23642/USN.29819858), 2025. Associated study, Ruseno, Chagas and Bechina, [Monocular vision-based drone distance estimation using object detection and regression for airspace monitoring](https://doi.org/10.1016/j.engappai.2026.115278).

* The [archive file](https://dataverse.no/api/access/datafile/267374) has 258,412,645 bytes. Dataverse publishes MD5 `9b759a29ad81fdbb8888dfc533ebdedb`. The converter checks the stronger SHA-256 recorded in the release validation.
* The server provides one complete ZIP, including other splits. Its download and whole-archive hash cover the complete file. The converter reads image and label members from the original YOLO training subset and the corresponding distance-folder copies only. It never extracts the entire ZIP.
* The same photographs occur in two folder layouts. The join requires a unique match by site and filename, identical JPEG bytes and identical stripped YOLO label text. A mismatched or missing counterpart causes preparation to fail. The join does not add an observation for the second copy.
* Kongsberg uses DJI Air 2S, Vestfold uses DJI Mavic 3 Enterprise. The numeric folder gives the reported distance in metres. The converter does not infer camera-centred slant range, a 3D position, independent flight IDs or focal lengths from these folders. Holding out one site also holds out an aircraft type. This is a short-range comparison only.

## Reuse and excluded sources

This repository supplies a preparation workflow. Original photographs and per-frame labels remain with their publishers and are fetched locally. Check the original terms before sharing derivative data. DataverseNO lists CC BY 4.0 for the Ruseno deposit. The archive also carries separate software and export metadata. No dataset-wide redistribution permission is inferred for AntiUAV3D. Cite the source datasets and record any subset or label transformation in publications.

* [LRDDv3](https://research.coe.drexel.edu/ece/imaple/lrddv3/) is an air-to-air source. The project page reports access on hold, prohibits redistribution, and describes distances to 175 m. It does not supply a 200–300 m comparison here.
* The [Yurchuk et al. project](https://github.com/Fuzzy-Org/vision-based-uav-ranging-dataset) links to a [Drive archive](https://drive.google.com/file/d/1zMb2W7dmTNch0wMR95ioaPd18JgviKPg/view). Its own `annotations.json` identifies the collection as “Multi-UAV Synthetic Dataset”, version 1.2. The annotation member SHA-256 was `1db1668d2652790dc05ae6c4033d6f3ef992e7e18f6659f99a625f87b7d47464`. This release is excluded from real-data preparation.
