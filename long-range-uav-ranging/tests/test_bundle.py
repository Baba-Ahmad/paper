"""Unit checks never appear as results. Integration checks read publisher files."""

import csv
import json
import math
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from uavrange.anti_fetch import AntiSource
from uavrange.bundle import INPUT, TRUTH, prepare, verify
from uavrange.sources import (
    Target,
    anti_targets,
    digest,
    from_yolo,
    select,
)


def point(x=0.0, z=200.0, i=0, seq="train_seq_0001"):
    # Numerical edge cases only. Never exported in a data bundle.
    return Target(
        "antiuav3d",
        seq,
        f"{i:06d}.jpg",
        "unit",
        30,
        20,
        (3.25, 1, 28, 20),
        math.hypot(x, z),
        (x, 0, z),
        (8, 8, 15, 10),
    )


class MeasurementTests(unittest.TestCase):
    def test_slant_is_not_axis_and_band_is_half_open(self):
        data = [point(0, 199, 0), point(160, 120, 1), point(0, 299.9, 2), point(0, 300, 3)]
        self.assertEqual([x.distance for x in select(data, "long", 0)], [200, 299.9])

    def test_selection_is_order_invariant_and_duplicate_free(self):
        data = [point(i=i) for i in range(7)] + [point(i=0, seq="train_seq_0002")]
        a = select(data, "all", 3)
        self.assertEqual(a, select(data[::-1], "all", 3))
        self.assertEqual(len({x.key for x in a}), 4)

    def test_yolo_round_trip_and_degenerate_boxes(self):
        a = point()
        fields = "0 " + " ".join(str(x) for x in a.yolo())
        for v, w in zip(from_yolo(fields, 30, 20), a.xyxy):
            self.assertAlmostEqual(v, w)
        with self.assertRaises(ValueError):
            replace(a, xyxy=(0, 0, 0, 15))
        with self.assertRaises(ValueError):
            from_yolo("0 0.3", 30, 20)

    def test_inference_schema_excludes_labels(self):
        self.assertEqual(set(INPUT) & set(TRUTH), {"id"})
        self.assertEqual(
            INPUT,
            (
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
            ),
        )

    def test_missing_or_nonfinite_position_fails(self):
        for xyz in [(), (0, 0), (math.nan, 0, 1), (0, 0, -200), (0, 0, 0)]:
            with self.subTest(xyz=xyz), self.assertRaises(ValueError):
                replace(point(), xyz=xyz)

    def test_bad_intrinsics_fail(self):
        for k in [(), (1, 0, 15, 10), (1, 1, math.nan, 10)]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                replace(point(), camera=k)

    def test_mismatched_range_fails(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            replace(point(160, 120), distance=120)

    def test_projected_center_differs_from_box_midpoint(self):
        a = point()
        self.assertEqual(a.projected_center, (15, 10))
        self.assertNotEqual(a.projected_center, (15.625, 10.5))
        with self.assertRaisesRegex(ValueError, "outside source box"):
            replace(a, xyxy=(1, 1, 2, 2))

    def test_other_sources_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported source"):
            replace(point(), source="distance_only")

    def test_camera_axis_order(self):
        p = replace(point(), xyz=(3, -4, 200), distance=math.sqrt(40025))
        self.assertAlmostEqual(p.projected_center[0], 15.12)
        self.assertAlmostEqual(p.projected_center[1], 9.84)

    def test_refuse_overwrite(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "Output exists"),
        ):
            prepare(SimpleNamespace(out=Path(tmp)))


@unittest.skipUnless(os.environ.get("UAVRANGE_CACHE"), "requires the documented release cache")
class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.cache = Path(os.environ["UAVRANGE_CACHE"])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "demo"

    def test_anti_reference_counts(self):
        with AntiSource(self.cache / "anti", None) as src:
            rows = anti_targets(src.annotations())
        self.assertEqual(len(rows), 81831)
        subset = select(rows, "long", 0)
        self.assertEqual(len(subset), 6911)
        self.assertEqual(len({r.group for r in subset}), 7)
        self.assertEqual(sum(r.short_side < 16 for r in subset), 1720)
        self.assertEqual(len({r.group for r in subset if r.short_side < 16}), 2)
        self.assertEqual(sum(200 <= r.xyz[2] < 300 for r in rows), 6912)

        self.assertEqual(sum(r.model == "drone_M4E" for r in subset), 6311)
        self.assertEqual(sum(r.model == "drone_M400" for r in subset), 600)
        self.assertTrue(
            all(
                math.isclose(math.sqrt(sum(v * v for v in r.xyz)), r.distance, abs_tol=1e-9)
                for r in subset
            )
        )

    def test_real_bundle_and_tamper_detection(self):
        args = SimpleNamespace(
            cache=self.cache,
            out=self.out,
            source="antiuav3d",
            val_group=["train_seq_0006", "train_seq_0022"],
            band="long",
            per_cell=20,
            anti_local=None,
        )
        # This test is offline after the README quick start.
        with patch.object(AntiSource, "_range", side_effect=AssertionError("cache miss")):
            prepare(args)
        with (self.out / "antiuav3d" / "inputs.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 140)
        self.assertEqual(sum(r["partition"] == "val" for r in rows), 40)
        self.assertEqual(
            json.loads((self.out / "summary.json").read_text())["sources"]["antiuav3d"]["selected"][
                "slant_200_to_300"
            ],
            140,
        )
        with (self.out / "antiuav3d" / "ground_truth.csv").open() as f:
            refs = {r["id"]: r for r in csv.DictReader(f)}
        groups = {"train": set(), "val": set()}
        for r in rows:
            g = refs[r["id"]]
            groups[r["partition"]].add(g["group"])
            x, y, z = (float(g[k]) for k in ("x_m", "y_m", "z_m"))
            distance = math.sqrt(x * x + y * y + z * z)
            self.assertTrue(200 <= distance < 300)
            self.assertAlmostEqual(float(g["slant_m"]), distance)
            self.assertAlmostEqual(
                float(g["projected_x_px"]), float(r["fx_px"]) * x / z + float(r["cx_px"])
            )
            self.assertAlmostEqual(
                float(g["projected_y_px"]), float(r["fy_px"]) * y / z + float(r["cy_px"])
            )
        self.assertFalse(groups["train"] & groups["val"])
        self.assertEqual(len(groups["train"]), 5)
        self.assertEqual(len(groups["val"]), 2)
        bad = next((self.out / "antiuav3d" / "labels" / "train").glob("*.txt"))
        initial = digest(bad)
        bad.write_text("0 0.5 0.5 0.5 0.5\n")
        with self.assertRaisesRegex(ValueError, "Checksum failure"):
            verify(self.out)
        ledger = self.out / "checksums.sha256"
        ledger.write_text(ledger.read_text().replace(initial, digest(bad)))
        with self.assertRaisesRegex(ValueError, "YOLO box mismatch"):
            verify(self.out)
