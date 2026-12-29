# Release validation

Prepared 29 December 2026 using Python 3.12.16, Pillow 13.0.0 and Linux. No model training, inference or estimator scoring was performed. [Starter summary](starter.json) records the precise groups, revisions and band counts.

## What was run

1. Read the publisher's AntiUAV3D training JSON using a pinned HTTP range and verify SHA-256. Read the trainval JPEG directory index and retrieve the selected training JPEGs. Download the Ruseno V1 archive from DataverseNO and verify size and digest. No AntiUAV3D test records or images were opened.
2. Run `bash reproduce.sh` using the downloaded sources in the local cache. All 16 tests passed, including the four checks that require real files. Numerical edge cases in the unit tests are excluded from the dataset.
3. Rebuild the same selection into a fresh destination using the cache. Both preparations produced identical checksum ledgers. A separate GNU `sha256sum` check passed for all 807 listed files. The verifier also caught a deliberately corrupted label in a disposable test copy after its checksum was recalculated.
4. Run both catalog exports. The long-range catalog matched a previous audit of the same release on all 6,911 sequence/frame keys and aircraft labels. Slant range, optical depth and box short side agreed within 0.0000005 of the previous six-decimal values in their respective units. This checks consistency with a prior computation on the same annotations.

## Starter records

| Source | Training | Development | Total | Groups |
|---|---:|---:|---:|---:|
| AntiUAV3D-real | 99 | 4 | 103 | 19 sequences |
| Ruseno | 124 | 173 | 297 | 2 sites |

There are 400 unique JPEG hashes. Of the 103 AntiUAV3D records, 21 are at 200–300 m and six of these have a box short side below 16 pixels. The deliberately small development subsets exercise group separation. They do not define the final scientific split.

## AntiUAV3D training annotation census

| Slant range in m | Count |
|---|---:|
| [0, 100) | 31,881 |
| [100, 200) | 43,038 |
| [200, 300) | 6,911 |
| [300, 400) | 1 |
| Total | 81,831 |

One annotated slant range is approximately 300.001807 m. Keeping the upper endpoint open matters. Filtering by camera Z would give 6,912 in the 200–300 m band. The slant-range subset has 6,311 M4E and 600 M400 observations from seven recording IDs. Only two IDs contribute the 1,720 observations with short side below 16 pixels. The census counts annotations. The initial image-level verification covers the starter sample.

## Reproduction fingerprints

Values are SHA-256 in the environment above. Use an unused output directory for each run and avoid changing CSV line endings or rounding. Compare the generated ledger before opening the bundle with tools that create extra files.

| Item | SHA-256 |
|---|---|
| Original AntiUAV3D train JSON | `b24a69378a895f7ff3e9a4f2a2e8f9660447bdb76a68a12320713ce21da19f50` |
| Original Ruseno ZIP | `8fe3d6e329c72debf2ad24e0708e83bf2ef460e9ce37ad6f382b14e9e8b6302d` |
| Starter checksums.sha256 | `955b206cdaa24f9898413688dd541b3efef18223d464d4fcb99230abb25e0ece` |
| Full train catalog CSV | `8c891eb098b774a2121de2a781a34659329cdb5e03e74c35a332ddf579014835` |
| 200–300 m catalog CSV | `00ed4446f18479e8b0e5e07d4945efbadab181b723e39433220a7cbdedf2c2b9` |

```bash
# After running the starter from the repository README
cmp docs/starter.json data/starter/summary.json
sha256sum data/starter/checksums.sha256
(cd data/starter && sha256sum --quiet --check checksums.sha256)
python -m uavrange catalog --out data/train.csv
python -m uavrange catalog --band long --out data/long-range.csv
```

The last two commands use new CSV paths and the existing source cache. For a quick unit-only check use `python -m unittest discover -s tests -v`. Without the cache environment variables, four integration tests explicitly skip. The shell script enables those tests and may download two additional AntiUAV3D training images strictly for integrity checks.
