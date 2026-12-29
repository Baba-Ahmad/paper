"""Write and independently check a portable, source-separated development bundle."""

import csv
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import __version__
from .anti_fetch import REVISION, TRAIN_SHA256, AntiSource
from .sources import (
    RUSENO_SHA256,
    Target,
    anti_targets,
    digest,
    from_yolo,
    jpeg_size,
    require,
    ruseno_archive,
    ruseno_rows,
    select,
)

YOLO_CONFIG = "train: images/train\nval: images/val\nnames:\n  0: UAV\n"
INPUT = (
    "id",
    "partition",
    "image",
    "image_sha256",
    "width_px",
    "height_px",
    "fx_px",
    "fy_px",
    "cx_px",
    "cy_px",
)
TRUTH = (
    "id",
    "source",
    "source_split",
    "group",
    "frame",
    "model",
    "xmin_px",
    "ymin_px",
    "xmax_px",
    "ymax_px",
    "short_side_px",
    "x_m",
    "y_m",
    "z_m",
    "slant_m",
    "reported_distance_m",
)
BBOX = TRUTH[6:10]
COORDS = TRUTH[11:14]


def truth(r):
    return (
        r.key,
        r.source,
        "train",
        r.group,
        r.frame,
        r.model,
        *r.xyxy,
        r.short_side,
        *(r.xyz or ("",) * 3),
        r.distance if r.xyz else "",
        "" if r.xyz else r.distance,
    )


def summary(rows):
    far = [r for r in rows if r.source == "antiuav3d" and 200 <= r.distance < 300]
    return {
        "observations": len(rows),
        "by_group": dict(Counter(r.group for r in rows)),
        "by_model": dict(Counter(r.model for r in rows)),
        "by_band_m": dict(Counter(r.band for r in rows)),
        "distance_definition": "camera_slant_m" if rows[0].xyz else "reported_folder_m",
        "slant_200_to_300": len(far) if rows[0].xyz else None,
        "short_side_under_16_in_slant_band": sum(r.short_side < 16 for r in far)
        if rows[0].xyz
        else None,
    }


def emit(folder, iterable, validation, seen, *, decoded=False):
    name = folder.name
    folder.mkdir()
    selected = []
    with (
        (folder / "inputs.csv").open("w", newline="", encoding="utf8") as fi,
        (folder / "ground_truth.csv").open("w", newline="", encoding="utf8") as fg,
    ):
        inputs, labels = csv.writer(fi), csv.writer(fg)
        inputs.writerow(INPUT)
        labels.writerow(TRUTH)
        for r, data in iterable:
            if not decoded:
                require(jpeg_size(data) == (r.width, r.height), f"Image size mismatch for {r.key}")
            h = sha256(data).hexdigest()
            require(h not in seen, f"Duplicate image bytes for {r.key} and {seen.get(h)}")
            seen[h] = r.key
            split = "val" if r.group in validation else "train"
            path = Path("images") / split / (r.key + ".jpg")
            lab = Path("labels") / split / (r.key + ".txt")
            for p in (path, lab):
                (folder / p).parent.mkdir(parents=True, exist_ok=True)
            (folder / path).write_bytes(data)
            (folder / lab).write_text("0 " + " ".join(map(str, r.yolo())) + "\n", encoding="ascii")
            inputs.writerow(
                (r.key, split, path.as_posix(), h, r.width, r.height, *(r.camera or ("",) * 4))
            )
            labels.writerow(truth(r))
            selected.append(r)
            if len(selected) % (20 if name == "antiuav3d" else 100) == 0:
                print(f"{name}: wrote {len(selected)} pairs", flush=True)
    require(selected, f"No images selected from {name}")
    groups = {r.group for r in selected}
    require(groups - validation, f"{name}: validation would consume all groups")
    if groups & validation:
        (folder / "data.yaml").write_text(YOLO_CONFIG, encoding="utf8")
    return summary(selected)


def anti_images(src, targets):
    # First read initializes the shared, read-only release index. The local
    # archive uses a seekable handle, so local reads must stay sequential.
    def get(r):
        for delay in (1, 3, 0):
            try:
                return r, src.image(r.group, r.frame)
            except OSError:
                if src.local is not None or not delay:
                    raise
                time.sleep(delay)

    yield get(targets[0])
    if src.local is not None:
        for item in targets[1:]:
            yield get(item)
        return
    with ThreadPoolExecutor(max_workers=3) as pool:
        for start in range(1, len(targets), 12):
            yield from pool.map(get, targets[start : start + 12])


def prepare(args):
    out = args.out.resolve()
    require(not out.exists(), f"Output exists. Use a fresh folder or verify {out}")
    require(
        out not in (args.cache.resolve(), *args.cache.resolve().parents),
        "Put cache outside the output directory",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = {}
    val = set(args.val_group)
    meta = {"version": __version__, "validation_groups": sorted(val), "sources": {}}
    with TemporaryDirectory(dir=out.parent, prefix=".prepare-") as tmp:
        root = Path(tmp) / "bundle"
        root.mkdir()
        allowed = set()
        if args.source in ("both", "ruseno"):
            allowed.update(("Kongsberg", "Vestfold"))
        if args.source in ("both", "antiuav3d"):
            with AntiSource(args.cache / "anti", args.anti_local) as src:
                print("Reading and validating AntiUAV3D training annotations", flush=True)
                pool = anti_targets(src.annotations())
                targets = select(pool, args.band, args.per_cell)
                remaining = {r.group for r in targets}
                allowed.update(remaining)
                require(val <= allowed, f"Unknown validation groups: {sorted(val - allowed)}")
                require(remaining - val, "No AntiUAV3D training group left")
                print(
                    f"AntiUAV3D: selected {len(targets)} of {len(pool)} training records",
                    flush=True,
                )
                it = anti_images(src, targets)
                data = emit(root / "antiuav3d", it, val, seen)
                meta["sources"]["antiuav3d"] = dict(
                    selected=data,
                    train_pool=summary(pool),
                    revision=REVISION,
                    train_json_sha256=TRAIN_SHA256,
                    band=args.band,
                    cap_per_group_per_100m=args.per_cell,
                )
        if args.source in ("both", "ruseno"):
            require(val <= allowed, f"Unknown validation groups: {sorted(val - allowed)}")
            require({"Kongsberg", "Vestfold"} - val, "No Ruseno training site left")
            print(
                "Checking the Ruseno archive and matching training images by site and filename",
                flush=True,
            )
            path = ruseno_archive(args.ruseno_zip, args.cache)
            data = emit(root / "ruseno", ruseno_rows(path), val, seen, decoded=True)
            meta["sources"]["ruseno"] = dict(
                selected=data, archive_sha256=RUSENO_SHA256, dataset_doi="10.23642/USN.29819858"
            )
        groups = {g for s in meta["sources"].values() for g in s["selected"]["by_group"]}
        require(not val - groups, f"Unknown validation groups: {sorted(val - groups)}")
        (root / "summary.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf8"
        )
        # All artifacts included, including each label. No absolute paths in the ledger.
        with (root / "checksums.sha256").open("w", encoding="utf8", newline="\n") as ledger:
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.name != "checksums.sha256":
                    ledger.write(f"{digest(p)}  {p.relative_to(root).as_posix()}\n")
        verify(root)
        root.rename(out)
    print(f"Saved {out}")


def read_rows(path, fields):
    with path.open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames or ()) == fields, f"Unexpected schema in {path}")
        rows = {}
        for row in reader:
            require(
                row["id"] not in rows and None not in row and None not in row.values(),
                f"Duplicate key or malformed record in {path}",
            )
            rows[row["id"]] = row
    return rows


def parse_optional(row, fields):
    vals = [row[k] for k in fields]
    if all(x == "" for x in vals):
        return ()
    return tuple(map(float, vals))


def verify(root):
    files = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
    require(not any(p.is_symlink() for p in root.rglob("*")), "Unexpected symbolic link")
    ledger = files.pop("checksums.sha256").read_text(encoding="utf8").splitlines()
    checked = set()
    for line in ledger:
        h, name = line.split("  ", 1)
        require(
            name in files and name not in checked and digest(files[name]) == h,
            f"Checksum failure for {name}",
        )
        checked.add(name)
    require(checked == set(files), "Some files are missing from the checksum ledger")
    meta = json.loads((root / "summary.json").read_text(encoding="utf8"))
    require(meta["sources"] and set(meta["sources"]) <= {"antiuav3d", "ruseno"}, "Unknown sources")
    val = set(meta["validation_groups"])
    seen, groups = set(), set()
    expected = {"summary.json"}
    for name, details in meta["sources"].items():
        if name == "antiuav3d":
            require(
                details["revision"] == REVISION and details["train_json_sha256"] == TRAIN_SHA256,
                "Unexpected AntiUAV3D release",
            )
        else:
            require(
                details["archive_sha256"] == RUSENO_SHA256
                and details["dataset_doi"] == "10.23642/USN.29819858",
                "Unexpected Ruseno release",
            )
        folder = root / name
        imgs = read_rows(folder / "inputs.csv", INPUT)
        refs = read_rows(folder / "ground_truth.csv", TRUTH)
        require(imgs and imgs.keys() == refs.keys(), "Inputs and references disagree")
        expected.update({name + "/inputs.csv", name + "/ground_truth.csv"})
        rows = []
        for key, i in imgs.items():
            g = refs[key]
            is_anti = name == "antiuav3d"
            require(g["source_split"] == "train" and g["source"] == name, "Wrong source split")
            require(
                bool(g["slant_m"]) == is_anti and bool(g["reported_distance_m"]) != is_anti,
                "Mixed distance conventions",
            )
            r = Target(
                name,
                g["group"],
                g["frame"],
                g["model"],
                int(i["width_px"]),
                int(i["height_px"]),
                tuple(float(g[k]) for k in BBOX),
                float(g["slant_m"] or g["reported_distance_m"]),
                parse_optional(g, COORDS),
                parse_optional(i, INPUT[6:]),
            )
            groups.add(r.group)
            rows.append(r)
            part = "val" if r.group in val else "train"
            require(r.key == key and part == i["partition"], "Key or recording partition mismatch")
            require(math.isclose(r.short_side, float(g["short_side_px"])), "Incorrect short side")
            img = f"{name}/images/{part}/{key}.jpg"
            lab = f"{name}/labels/{part}/{key}.txt"
            expected.update({img, lab})
            require(i["image"] == img[len(name) + 1 :], "Image path mismatch")
            data = files[img].read_bytes()
            h = sha256(data).hexdigest()
            require(
                h == i["image_sha256"] and h not in seen, f"Image hash duplicate/mismatch {key}"
            )
            seen.add(h)
            require(jpeg_size(data) == (r.width, r.height), f"JPEG size mismatch {key}")
            bounds = from_yolo(files[lab].read_text(encoding="ascii"), r.width, r.height)
            require(
                max(abs(a - b) for a, b in zip(bounds, r.xyxy)) < 1e-6, f"YOLO box mismatch {key}"
            )
        local_groups = {r.group for r in rows}
        require(local_groups - val, "No training groups")
        if local_groups & val:
            expected.add(name + "/data.yaml")
            require(
                (folder / "data.yaml").read_text(encoding="utf8") == YOLO_CONFIG,
                "Incorrect YOLO dataset paths or class",
            )
        require(summary(rows) == details["selected"], "Incorrect summary")
        print(
            f"{name}: {len(rows)} verified image, box and distance records; "
            f"{len(local_groups)} groups",
            flush=True,
        )
    require(val <= groups and expected == checked, "Incorrect groups or unexpected files")
    print(f"All {len(checked)} file checksums passed.")


def catalog(args):
    """Export just the original training pool as rows with source-relative image paths."""
    path = args.out
    require(not path.exists(), f"Output exists: {path}")
    with AntiSource(args.cache / "anti", args.anti_local) as src:
        records = anti_targets(src.annotations())
    rows = select(records, args.band, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "catalog.csv"
        with part.open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow((*TRUTH, "source_image", *INPUT[4:]))
            for r in rows:
                writer.writerow(
                    (
                        *truth(r),
                        f"trainval/images/{r.group}/{r.frame}",
                        r.width,
                        r.height,
                        *r.camera,
                    )
                )
        part.rename(path)
    print(f"{len(rows)} AntiUAV3D training annotations saved to {path} (no JPEGs requested)")
    print(f"SHA-256 {digest(path)}")
