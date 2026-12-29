"""Paired validation metrics. No model training, filtering by IoU or test-set access."""

import csv
import json
import math
from collections import defaultdict
from statistics import fmean

from .bundle import BBOX, INPUT, TRUTH, read_rows, verify
from .sources import digest, require

FIELDS = ("id", *BBOX, "slant_m")


def iou(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - x * y
    return x * y / union


def score(row, ref, image):
    values = [row[field] for field in FIELDS[1:]]
    if not any(values):
        return None
    require(all(values), f"Partial prediction for {row['id']}")
    x1, y1, x2, y2, d = map(float, values)
    require(
        0 <= x1 < x2 <= int(image["width_px"])
        and 0 <= y1 < y2 <= int(image["height_px"])
        and math.isfinite(d)
        and d > 0,
        f"Invalid prediction for {row['id']}",
    )
    box = (x1, y1, x2, y2)
    truth = tuple(float(ref[k]) for k in BBOX)
    return iou(box, truth), abs(d - float(ref["slant_m"]))


def metrics(scores):
    return {
        "mean_iou": fmean(v for v, e in scores),
        "mae_m": fmean(e for v, e in scores),
        "rmse_m": math.sqrt(fmean(e * e for v, e in scores)),
    }


def summarize(pairs):
    shared = [(a, b) for a, b in pairs if a is not None and b is not None]
    result = {
        "frames": len(pairs),
        "raw_available": sum(a is not None for a, b in pairs),
        "refined_available": sum(b is not None for a, b in pairs),
        "paired": len(shared),
    }
    if shared:
        raw = metrics([a for a, b in shared])
        refined = metrics([b for a, b in shared])
        result.update(
            raw=raw,
            refined=refined,
            refined_minus_raw={k: refined[k] - raw[k] for k in raw},
            improved_range=sum(b[1] < a[1] for a, b in shared),
            better_iou_worse_range=sum(b[0] > a[0] and b[1] > a[1] for a, b in shared),
        )
    return result


def compare(images, refs, raw, refined):
    keys = {k for k, v in images.items() if v["partition"] == "val"}
    require(
        keys and keys == raw.keys() == refined.keys(),
        "Both files must contain every validation ID exactly once and no other IDs",
    )
    slices = defaultdict(list)
    for key in sorted(keys):
        ref = refs[key]
        pair = tuple(score(pred[key], ref, images[key]) for pred in (raw, refined))
        lower = 50 * int(float(ref["slant_m"]) // 50)
        size = "under_16" if float(ref["short_side_px"]) < 16 else "at_least_16"
        for name in (
            "overall",
            f"slant_m_[{lower},{lower+50})",
            f"short_px_{size}",
            "group_" + ref["group"],
        ):
            slices[name].append(pair)
    return {key: summarize(rows) for key, rows in slices.items()}


def run(args):
    root = args.bundle.resolve()
    require(not args.out.resolve().is_relative_to(root), "Save results outside the verified bundle")
    verify(root)
    source = next(iter(json.loads((root / "summary.json").read_text())["sources"]))
    images = read_rows(root / source / "inputs.csv", INPUT)
    require(any(i["partition"] == "val" for i in images.values()), "No development groups")
    if args.template:
        require(not args.raw and not args.refined, "Template takes no predictions")
        with args.out.open("x", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            writer.writerows(
                (k, "", "", "", "", "") for k, i in images.items() if i["partition"] == "val"
            )
        return
    require(args.raw and args.refined, "Supply --raw and --refined or use --template")
    refs = read_rows(root / source / "ground_truth.csv", TRUTH)
    result = compare(images, refs, read_rows(args.raw, FIELDS), read_rows(args.refined, FIELDS))
    report = {
        "source": source,
        "partition": "val",
        "bundle_sha256": digest(root / "checksums.sha256"),
        "raw_sha256": digest(args.raw),
        "refined_sha256": digest(args.refined),
        "scores": result,
    }
    data = json.dumps(report, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf8") as f:
        f.write(data + "\n")
    print(json.dumps(result["overall"], indent=2))
