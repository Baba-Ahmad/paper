"""Source-specific measurements. All inputs to the converters come from the training release."""

import json
import math
import re
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image

RUSENO = "https://dataverse.no/api/access/datafile/267374"
RUSENO_SHA256 = "8fe3d6e329c72debf2ad24e0708e83bf2ef460e9ce37ad6f382b14e9e8b6302d"
RUSENO_BYTES = 258412645
SITES = {"Kongsberg": ("DJI Air 2S", 124), "Vestfold": ("DJI Mavic 3 Enterprise", 173)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jpeg_size(data):
    with Image.open(BytesIO(data)) as im:
        require(im.format == "JPEG", "Expected a JPEG")
        im.load()  # Reject truncated JPEGs, including valid headers with missing bodies.
        return im.size


@dataclass(frozen=True, slots=True)
class Target:
    source: str
    group: str
    frame: str
    model: str
    width: int
    height: int
    xyxy: tuple
    distance: float
    xyz: tuple = ()
    camera: tuple = ()

    def __post_init__(self):
        require(self.width > 0 and self.height > 0, "Invalid image dimensions")
        x1, y1, x2, y2 = self.xyxy
        require(
            0 <= x1 < x2 <= self.width and 0 <= y1 < y2 <= self.height,
            f"Invalid original box for {self.group}/{self.frame}",
        )
        require(math.isfinite(self.distance) and self.distance > 0, "Invalid distance")
        require(
            re.fullmatch(r"[a-zA-Z0-9_-]+", self.group)
            and re.fullmatch(r"[a-zA-Z0-9_.-]+\.jpg", self.frame),
            "Unsafe input key",
        )
        if self.source == "antiuav3d":
            require(
                len(self.xyz) == 3
                and self.xyz[2] > 0
                and math.isclose(math.hypot(*self.xyz), self.distance, rel_tol=1e-12),
                "Inconsistent camera-centre distance",
            )
            require(
                len(self.camera) == 4
                and all(map(math.isfinite, self.camera))
                and min(self.camera[:2]) > 0,
                "Invalid calibration",
            )
        else:
            require(
                self.source == "ruseno" and not self.xyz and not self.camera,
                "Unsupported measurement convention",
            )

    @property
    def key(self):
        return f"{self.source}__{self.group}__{self.frame[:-4]}"

    @property
    def short_side(self):
        left, top, right, bottom = self.xyxy
        return min(right - left, bottom - top)

    @property
    def band(self):
        lower = int(self.distance // 100) * 100
        return f"[{lower},{lower + 100})"

    def yolo(self):
        left, top, right, bottom = self.xyxy
        return (
            (left + right) / (2 * self.width),
            (top + bottom) / (2 * self.height),
            (right - left) / self.width,
            (bottom - top) / self.height,
        )


def anti_record(row):
    seq, frame = row["seq_id"], row["frame_id"]
    require(
        re.fullmatch("train_seq_[0-9]{4}", seq) and re.fullmatch(r"[0-9]+\.jpg", frame),
        "Non-training ID or invalid filename",
    )
    labels = row["annos"]
    require(
        all(len(labels[k]) == 1 for k in ("box", "box2d", "fine_class")),
        f"Expected one annotated UAV for {seq}/{frame}",
    )
    info = row["image_info"]
    (fx, skew, cx), (yx, fy, cy), bottom = info["intrinsic"]
    require(skew == yx == 0 and list(bottom) == [0, 0, 1], "Unexpected pinhole matrix")
    xyz = tuple(labels["box"][0][:3])
    return Target(
        "antiuav3d",
        seq,
        frame,
        labels["fine_class"][0],
        info["image_w"],
        info["image_h"],
        tuple(labels["box2d"][0]),
        math.hypot(*xyz),
        xyz,
        (fx, fy, cx, cy),
    )


def anti_targets(data):
    records = json.loads(data)
    targets = [anti_record(r) for r in records]
    require(len({r.key for r in targets}) == len(targets), "Duplicate annotation key")
    return targets


def select(targets, band, per_cell):
    """Uniform positions in frame-ID order, including neither label-based error nor model scores."""
    groups = defaultdict(list)
    for row in targets:
        if band == "long" and not 200 <= row.distance < 300:
            continue
        groups[row.group, row.band].append(row)
    result = []
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda x: x.frame)
        n = len(rows)
        k = min(per_cell, n) if per_cell else n
        result.extend(rows[(2 * i + 1) * n // (2 * k)] for i in range(k))
    require(result, "Empty selection")
    # Avoid introducing label-based ordering in the exported input manifest.
    return sorted(result, key=lambda r: r.key)


def ruseno_archive(local: Path | None, cache: Path):
    path = local if local else cache / "ruseno.zip"
    if not local and not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            staged = Path(tmp) / "download"
            with urlopen(RUSENO, timeout=120) as response, staged.open("wb") as f:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    require(f.tell() + len(chunk) <= RUSENO_BYTES, "Unexpected archive size")
                    f.write(chunk)
            require(digest(staged) == RUSENO_SHA256, "Source download checksum mismatch")
            staged.replace(path)
    require(
        path.stat().st_size == RUSENO_BYTES and digest(path) == RUSENO_SHA256,
        f"Expected the pinned DataverseNO V1 archive at {path}",
    )
    return path


def from_yolo(label, width, height):
    fields = label.split()
    require(len(fields) == 5 and fields[0] == "0", "Expected a single class-0 UAV")
    cx, cy, w, h = map(float, fields[1:])
    return (
        (cx - w / 2) * width,
        (cy - h / 2) * height,
        (cx + w / 2) * width,
        (cy + h / 2) * height,
    )


def ruseno_rows(archive):
    """Only read images and labels belonging to the original YOLO training subset."""
    with ZipFile(archive) as z:
        paths = [PurePosixPath(n) for n in z.namelist() if n.endswith(".jpg")]
        for site, (model, expected) in SITES.items():
            by_distance = defaultdict(list)
            train = {}
            for p in paths:
                if len(p.parts) != 5:
                    continue
                _, family, section, sub, name = p.parts
                if family == f"DistanceEstimation{site}Dataset" and section == "images":
                    by_distance[name].append(p)
                if family == f"YOLOtrained{site}Dataset" and (section, sub) == ("train", "images"):
                    require(name not in train, "Duplicate training image")
                    train[name] = p
            require(len(train) == expected, f"Unexpected number of {site} training images")
            for name, p in sorted(train.items()):
                matches = by_distance[name]
                require(len(matches) == 1, f"Missing or ambiguous distance for {name}")
                q = matches[0]
                raw = z.read(str(p))
                require(raw == z.read(str(q)), f"Image disagreement for {name}")
                labels = [
                    z.read(str(path.with_suffix(".txt")).replace("/images/", "/labels/"))
                    .decode("utf-8")
                    .strip()
                    for path in (p, q)
                ]
                require(labels[0] == labels[1], f"Box disagreement for {name}")
                w, h = jpeg_size(raw)
                yield (
                    Target(
                        "ruseno",
                        site,
                        name,
                        model,
                        w,
                        h,
                        from_yolo(labels[0], w, h),
                        float(q.parent.name),
                    ),
                    raw,
                )
