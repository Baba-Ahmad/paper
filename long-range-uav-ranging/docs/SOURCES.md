# Provenance and measurement conventions

## AntiUAV3D-real

Tang et al., [AntiUAV3D, preprint](https://arxiv.org/abs/2612.18553), especially the 3D annotation procedure in Section 3. Use the [public data documentation](https://github.com/stanginch/AntiUAV3D/blob/cce3c9522778a08e70c395655d3084fb3c08d5be/docs/antiuav3d-real/README.md) and [original dataset](https://huggingface.co/datasets/stanginch/AntiUAV3D/tree/0c79a70bf2ce91c357534d9e2966049fad0e10b0) when citing or downloading.

* Release revision `0c79a70bf2ce91c357534d9e2966049fad0e10b0`. Only `train/data_info.json` and JPEGs identified by its training keys are eligible. The publisher stores these JPEGs in the shared `trainval/images` directory. No validation, combined trainval, or test annotations are loaded. The shared ZIP image directory contains filenames from both training and validation. Image access is restricted to verified training keys.
* The loader selects compressed members with HTTP byte ranges. It checks the image directory SHA-256, member names, lengths, ZIP CRCs, the training JSON SHA-256 and training membership. The extracted-directory fallback verifies the training JSON, names and decoded image dimensions. It cannot verify a local JPEG against the archive CRC without the archive. Prefer the pinned remote source or original ZIP for a first reproduction.
* Original camera axes point right, down and forward. The optical depth is Z. The slant range in metres is the Euclidean norm of the annotated camera-relative centre (X,Y,Z). The per-frame intrinsic matrix is stored as fx, fy, cx, cy in pixels. The converter accepts only standard zero-skew matrices for this release.
* The authors projected oriented 3D cuboids using camera and flight records and inspected the projections. Reference boxes and centre coordinates therefore share a geometric source. A box score measures agreement with those annotations. It cannot independently certify visible silhouette boundaries or physical ranging accuracy.
* The public identifiers are anonymized. A sequence holdout is evidence of separation by those IDs only. No independent-flight, camera-disjoint or blind-test claim follows. Training membership in upstream pretrained checkpoints must be assessed separately.

## Admission of another dataset

An additional source must provide real ground-camera frames, matched 2D UAV boxes, camera intrinsics at the image resolution, and measured or traceable metric 3D centres in the camera frame. Positions published in another frame need a verified transformation and time association. Confirm observations in the 200–300 m slant-range interval from training annotations before admitting the source. A scalar distance and a 2D box do not supply an independently labelled 3D centre.

* [MMAUD](https://ntu-aris.github.io/MMAUD/) reports a maximum of 100 m for V2 and V3.
* [LAA3D-real](https://arxiv.org/abs/2511.19057), Section 3.1, estimates camera parameters and fits object poses to video. We could not verify eligible multirotor training observations with independent 3D references in the target band.
* [SRCF-UAV](https://huggingface.co/datasets/mingmingmo/SRCF-UAV/tree/d1df7ac95ce3293db01e1ff6f42042c516c816ea/annotations/velocity-v2) includes calibration and positions. In the archived velocity-v2 geometry, the farthest of 15,527 training keyframes is 18.86 m. See [the numerical check](VALIDATION.md#checking-an-alternative-source).

No third-party image or per-frame annotation is mirrored here. Cite Tang et al. and the public release when publishing results. Confirm the original terms before distributing data or derivatives.
