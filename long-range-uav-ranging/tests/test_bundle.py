"""Unit checks never appear as results. Integration checks read publisher files."""

import csv
import hashlib
import json
import math
import os
import tempfile
import unittest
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
    ruseno_archive,
    ruseno_rows,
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
        (20, 20, 15, 10),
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
            Target("ruseno", "Vestfold", "abc.jpg", "uav", 20, 20, (0, 0, 0, 15), 5)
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

    def test_invalid_distance_or_calibration_raises(self):
        with self.assertRaises(ValueError):
            point(z=float("nan"))
        with self.assertRaises(ValueError):
            Target(
                "antiuav3d",
                "train_seq_0001",
                "0.jpg",
                "uav",
                20,
                20,
                (0, 0, 12, 15),
                5,
                (0, 0, 6),
                (1, 1, 0, 0),
            )
        with self.assertRaises(ValueError):
            Target("ruseno", "Kongsberg", "0.jpg", "uav", 20, 20, (0, 0, 12, 15), 5, (0, 0, 5))

    def test_refuse_overwrite(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "Output exists"),
        ):
            prepare(SimpleNamespace(out=Path(tmp)))

    def test_untrusted_archive_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "bad.zip"
            f.touch()
            with self.assertRaises(ValueError):
                ruseno_archive(f, Path(tmp))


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

    def test_unique_ruseno_training_records(self):
        z = ruseno_archive(self.cache / "ruseno.zip", self.cache)
        by_hash = {hashlib.sha256(image).hexdigest(): r for r, image in ruseno_rows(z)}
        self.assertEqual(len(by_hash), 297)
        self.assertEqual(sum(r.group == "Kongsberg" for r in by_hash.values()), 124)
        self.assertEqual(
            {min(r.distance for r in by_hash.values()), max(r.distance for r in by_hash.values())},
            {4, 75},
        )
        self.assertTrue(all(not r.xyz and not r.camera for r in by_hash.values()))

    def test_real_bundle_and_tamper_detection(self):
        args = SimpleNamespace(
            cache=self.cache,
            out=self.out,
            source="both",
            val_group=["train_seq_0013", "Vestfold"],
            band="all",
            per_cell=3,
            anti_local=None,
            ruseno_zip=self.cache / "ruseno.zip",
        )
        # This test is offline after the README quick start.
        with patch.object(AntiSource, "_range", side_effect=AssertionError("cache miss")):
            prepare(args)
        with (self.out / "antiuav3d" / "inputs.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 103)
        self.assertEqual(sum(r["partition"] == "val" for r in rows), 4)
        self.assertEqual(
            json.loads((self.out / "summary.json").read_text())["sources"]["antiuav3d"]["selected"][
                "slant_200_to_300"
            ],
            21,
        )
        bad = next((self.out / "antiuav3d" / "labels" / "train").glob("*.txt"))
        initial = digest(bad)
        bad.write_text("0 0.5 0.5 0.5 0.5\n")
        with self.assertRaisesRegex(ValueError, "Checksum failure"):
            verify(self.out)
        ledger = self.out / "checksums.sha256"
        ledger.write_text(ledger.read_text().replace(initial, digest(bad)))
        with self.assertRaisesRegex(ValueError, "YOLO box mismatch"):
            verify(self.out)
