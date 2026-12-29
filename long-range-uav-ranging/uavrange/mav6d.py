"""Pinned, training-only MAV6D Phantom 4 close-range controls."""

import math
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import HTTPCookieProcessor, build_opener

from .sources import Target, require

SHARE = (
    "https://westlakeu-my.sharepoint.com/:f:/g/personal/zhao_lab_westlake_edu_cn/"
    "EkrnS8qa6tpLmjUKE5xJ6FkBLQTdV2NFWDYU5LlF0Lbfeg?e=pTbvFf"
)
API = (
    "https://westlakeu-my.sharepoint.com/personal/zhao_lab_westlake_edu_cn/"
    "_api/web/GetFileByServerRelativeUrl('/personal/zhao_lab_westlake_edu_cn/"
    "Documents/MAV6D/{path}')/$value"
)
MANIFEST = Path(__file__).with_suffix(".sha256")
# Calibration and model constants from the authors' util.py (pinned in the manifest).
K = (1979.4, 1979.1, 976.8189, 533.9717)
D = (-0.2306, 0.1497, -0.00089582, -0.00086321, -0.0522086113480487)
WORLD_TO_CAMERA = (
    (0.6685859, -0.74342, 0.01787715, -0.3814142759180792),
    (0.01558769, -0.01002444, -0.99982825, 1.604836888783723),
    (0.74347153, 0.66874974, 0.004886, 3.035574156448842),
)
CORNERS = tuple(product((-0.18, 0.16), (-0.16, 0.18), (-0.17, 0.06)))
CENTER = (-0.01, 0.01, -0.055)
# Only these five projected cuboids cross an image edge in the pinned selection.
PARTIAL = {"03/0301/" + str(frame) + ".txt" for frame in (20, 119, 186, 219, 650)}


def metadata():
    return {
        "manifest_sha256": sha256(MANIFEST.read_text(encoding="ascii").encode()).hexdigest(),
        "camera_model": "opencv_brown_conrady",
        "distortion_k1_k2_p1_p2_k3": list(D),
        "reference": "projected_phantom4_cuboid_and_its_3d_center",
        "band": "indoor",
        "excluded_partial": sorted(PARTIAL),
    }


def project(xyz):
    require(xyz[2] > 0, "Behind camera")
    x, y = xyz[0] / xyz[2], xyz[1] / xyz[2]
    k1, k2, p1, p2, k3 = D
    r = x * x + y * y
    radial = 1 + r * (k1 + r * (k2 + r * k3))
    return (
        K[0] * (x * radial + 2 * p1 * x * y + p2 * (r + 2 * x * x)) + K[2],
        K[1] * (y * radial + p1 * (r + 2 * y * y) + 2 * p2 * x * y) + K[3],
    )


def geometry(label):
    fields = label.split()
    require(
        len(fields) == 16 and fields[0].isdigit() and fields[0] == fields[8],
        "Missing or unsynchronized Vicon poses",
    )
    require(all(math.isfinite(float(v)) for v in fields), "Nonfinite pose")
    position = tuple(map(float, fields[9:12]))
    q = tuple(map(float, fields[12:]))
    norm = math.hypot(*q)
    require(abs(norm - 1) < 1e-4, "Invalid rotation")
    x, y, z, w = (v / norm for v in q)
    rotation = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )

    def transform(point):
        world = tuple(
            t + sum(a * b for a, b in zip(row, point)) for t, row in zip(position, rotation)
        )
        return tuple(row[3] + sum(a * b for a, b in zip(row, world)) for row in WORLD_TO_CAMERA)

    xyz = transform(CENTER)
    pixels = [project(xyz), *(project(transform(pt)) for pt in CORNERS)]
    u, v = zip(*pixels)
    return xyz, (min(u), min(v), max(u), max(v)), pixels


def check_keypoints(label, pixels):
    fields = label.split()
    require(len(fields) == 21 and fields[0] == "0", "Invalid keypoint label")
    for i, (u, v) in enumerate(pixels):
        require(
            abs(float(fields[1 + 2 * i]) * 1920 - u) < 0.002
            and abs(float(fields[2 + 2 * i]) * 1080 - v) < 0.002,
            "Released keypoint mismatch",
        )


class Source:
    def __init__(self, root, local):
        self.root = root
        self.local = local
        self.session = None
        self.hashes = {}
        for line in MANIFEST.read_text(encoding="ascii").splitlines():
            checksum, path = line.split("  ")
            require(
                path not in self.hashes
                and not Path(path).is_absolute()
                and ".." not in Path(path).parts,
                "Invalid manifest",
            )
            self.hashes[path] = checksum

    def read(self, path):
        expected = self.hashes[path]
        target = self.root / path
        if self.local or target.exists():
            data = target.read_bytes()
        else:
            if self.session is None:
                self.session = build_opener(HTTPCookieProcessor())
                with self.session.open(SHARE, timeout=60):
                    pass
            with self.session.open(API.format(path=path), timeout=60) as response:
                data = response.read(4 * 1024 * 1024)
        require(sha256(data).hexdigest() == expected, f"Unexpected MAV6D bytes: {path}")
        if not self.local and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=target.parent) as temp:
                staging = Path(temp) / "download"
                staging.write_bytes(data)
                staging.replace(target)
        return data

    def records(self):
        self.read("util.py")  # verify provenance, never execute downloaded code
        names = [
            line.split("/phantom4/")[-1]
            for line in self.read("phantom4/train.txt").decode().splitlines()
        ]
        for path in sorted(self.hashes):
            if not path.startswith("phantom4/JPEGImages/"):
                continue
            _, _, a, b, frame = path.split("/")
            require(names.count(path.removeprefix("phantom4/")) == 1, "Not a unique training key")
            suffix = f"{a}/{b}/{frame[:-4]}.txt"
            xyz, box, pixels = geometry(self.read("phantom4/labels/" + suffix).decode())
            diagnostic = "phantom4/labels_yolo6d/" + suffix
            if diagnostic in self.hashes:
                check_keypoints(self.read(diagnostic).decode(), pixels)
            inside = 0 <= box[0] and 0 <= box[1] and box[2] <= 1920 and box[3] <= 1080
            require(inside == (suffix not in PARTIAL), "Unexpected truncation status")
            if not inside:
                continue
            yield Target(
                "mav6d", f"{a}_{b}", frame, "Phantom4", 1920, 1080, box, math.hypot(*xyz), xyz, K
            ), self.read(path)


def verify_images(imgs):
    hashes = Source(None, True).hashes
    expected = {}
    for path, h in hashes.items():
        if path.startswith("phantom4/JPEGImages/"):
            _, _, a, b, frame = path.split("/")
            if f"{a}/{b}/{frame[:-4]}.txt" not in PARTIAL:
                expected[f"mav6d__{a}_{b}__{frame[:-4]}"] = h
    require(
        expected == {k: r["image_sha256"] for k, r in imgs.items()},
        "Incorrect MAV6D image selection",
    )
