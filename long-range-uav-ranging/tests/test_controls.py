"""Synthetic unit cases and an opt-in check against publisher training files."""

import csv
import math
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from uavrange import mav6d
from uavrange.bundle import prepare, verify
from uavrange.compare import compare, FIELDS, read_rows
from uavrange.sources import digest


class Controls(unittest.TestCase):
    def test_camera_space_cuboid_center(self):
        # Identity rotation and zero translation in the tracking coordinate system.
        pose = "101 0 0 0 0 0 0 1 101 0 0 0 0 0 0 1"
        xyz, box, pixels = mav6d.geometry(pose)
        for value, row in zip(xyz, mav6d.WORLD_TO_CAMERA):
            self.assertAlmostEqual(value, row[3] - 0.01 * row[0] + 0.01 * row[1] - 0.055 * row[2])
        self.assertEqual(len(pixels), 9)
        self.assertTrue(box[0] < pixels[0][0] < box[2])
        self.assertEqual(mav6d.project((0, 0, 3)), mav6d.K[2:])
        with self.assertRaisesRegex(ValueError, "unsynchronized"):
            mav6d.geometry(pose.replace("101", "102", 1))
        with self.assertRaisesRegex(ValueError, "rotation"):
            mav6d.geometry(pose[:-1] + "0")
        with self.assertRaisesRegex(ValueError, "keypoint"):
            mav6d.check_keypoints("0 " * 21, pixels)

    def test_download_rejects_wrong_content(self):
        with TemporaryDirectory() as tmp, patch.object(mav6d, "build_opener") as build:
            src = mav6d.Source(Path(tmp), False)
            build.return_value.open.return_value.__enter__.return_value.read.return_value = b"html"
            with self.assertRaisesRegex(ValueError, "Unexpected MAV6D bytes"):
                src.read("util.py")
            self.assertFalse((Path(tmp) / "util.py").exists())

    @unittest.skipUnless(os.getenv("MAV6D_ROOT"), "requires the pinned MAV6D training files")
    def test_real_control(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "verified"
            prepare(
                SimpleNamespace(
                    action="mav6d",
                    local=Path(os.environ["MAV6D_ROOT"]),
                    out=dest,
                    cache=Path(tmp) / "offline",
                    val_group=["03_0301", "03_0310"],
                )
            )
            with (dest / "mav6d" / "inputs.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 135)
            self.assertEqual(sum(r["partition"] == "val" for r in rows), 35)
            self.assertEqual(len({r["image_sha256"] for r in rows}), 135)
            meta = dest / "summary.json"
            old = digest(meta)
            meta.write_text(meta.read_text().replace("-0.2306", "-0.2307"))
            ledger = dest / "checksums.sha256"
            ledger.write_text(ledger.read_text().replace(old, digest(meta)))
            with self.assertRaisesRegex(ValueError, "provenance"):
                verify(dest)


class PairedScores(unittest.TestCase):
    def setUp(self):
        self.imgs = {k: dict(partition="val", width_px=20, height_px=20) for k in "abc"}
        self.imgs["train"] = dict(partition="train")
        self.exact = dict(zip(FIELDS[1:], ["1", "1", "11", "11", "250"]))
        self.refs = {k: dict(self.exact, group="one", short_side_px="10") for k in "abc"}
        self.raw = {k: dict(self.exact, id=k, xmax_px="9", slant_m="252") for k in "abc"}
        self.fixed = {k: dict(self.exact, id=k, slant_m="247") for k in "abc"}
        self.miss = dict.fromkeys(FIELDS[1:], "")

    def test_better_overlap_can_worsen_range(self):
        self.raw["a"].update(self.miss)
        self.fixed["b"].update(self.miss)
        report = compare(self.imgs, self.refs, self.raw, self.fixed)
        r = report["overall"]
        self.assertEqual(r["frames"], 3)
        self.assertEqual((r["paired"], r["raw_available"], r["refined_available"]), (1, 2, 2))
        self.assertEqual(r["better_iou_worse_range"], 1)
        self.assertAlmostEqual(r["raw"]["mean_iou"], 0.8)
        self.assertEqual(r["refined_minus_raw"]["mae_m"], 1)
        self.assertEqual(r, report["slant_m_[250,300)"])
        self.assertEqual(r, report["short_px_under_16"])

    def test_misses_and_rmse(self):
        self.fixed["a"]["slant_m"] = "250"
        self.assertAlmostEqual(
            compare(self.imgs, self.refs, self.raw, self.fixed)["overall"]["refined"]["rmse_m"],
            math.sqrt(6),
        )
        for row in self.fixed.values():
            row.update(self.miss)
        r = compare(self.imgs, self.refs, self.raw, self.fixed)["overall"]
        self.assertEqual(r["paired"], 0)
        self.assertNotIn("refined", r)

    def test_reject_bad_predictions_or_keys(self):
        for bad in (dict(slant_m="nan"), dict(slant_m=""), dict(xmin_px="-1"), dict(ymax_px="1")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare(
                    self.imgs, self.refs, self.raw, dict(self.fixed, a=dict(self.fixed["a"], **bad))
                )
        for bad in ({}, dict(self.raw, train=self.raw["a"])):
            with self.assertRaises(ValueError):
                compare(self.imgs, self.refs, bad, self.fixed)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.csv"
            path.write_text(",".join(FIELDS) + "\na,,,,,\na,,,,,\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_rows(path, FIELDS)
