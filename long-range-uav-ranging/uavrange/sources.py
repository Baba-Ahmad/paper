"""Source-specific measurements. All inputs to the converters come from the training release."""

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

from PIL import Image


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
    xyz: tuple
    camera: tuple

    def __post_init__(self):
        require(self.width > 0 and self.height > 0, "Invalid image dimensions")
        x1, y1, x2, y2 = self.xyxy
        require(
            0 <= x1 < x2 <= self.width and 0 <= y1 < y2 <= self.height,
            f"Invalid original box for {self.group}/{self.frame}",
        )
        require(math.isfinite(self.distance) and self.distance > 0, "Invalid distance")
        if self.source == "mav6d":
            from .mav6d import K

            require(
                self.camera == K
                and (self.width, self.height) == (1920, 1080)
                and self.model == "Phantom4",
                "Wrong MAV6D calibration or model",
            )
            require(
                re.fullmatch(r"[0-9]{2}_[0-9]{4}", self.group)
                and re.fullmatch(r"[1-9][0-9]*\.jpg", self.frame),
                "Invalid MAV6D key",
            )
        else:
            require(self.source == "antiuav3d", "Unsupported source")
            require(
                re.fullmatch("train_seq_[0-9]{4}", self.group)
                and re.fullmatch(r"[0-9]{6}\.jpg", self.frame),
                "Invalid training key",
            )
        require(
            len(self.xyz) == 3
            and all(map(math.isfinite, self.xyz))
            and self.xyz[2] > 0
            and math.isclose(math.hypot(*self.xyz), self.distance, rel_tol=1e-12),
            "Missing XYZ or inconsistent camera-centre distance",
        )
        require(
            len(self.camera) == 4
            and all(map(math.isfinite, self.camera))
            and min(self.camera[:2]) > 0,
            "Missing or invalid camera calibration",
        )
        # This release projects cuboids. Check alignment without equating a
        # projected 3D centre to the midpoint of the enclosing rectangle.
        u, v = self.projected_center
        require(
            x1 <= u <= x2 and y1 <= v <= y2,
            f"Projected centre outside source box for {self.group}/{self.frame}",
        )

    @property
    def projected_center(self):
        if self.source == "mav6d":
            from .mav6d import project

            return project(self.xyz)
        x, y, z = self.xyz
        fx, fy, cx, cy = self.camera
        return fx * x / z + cx, fy * y / z + cy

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
    require(len(labels["box"][0]) == 9, "Missing components in 3D box")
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
