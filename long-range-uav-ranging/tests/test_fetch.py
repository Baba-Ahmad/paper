"""Offline error-path checks. Set UAVRANGE_LIVE_CACHE for the publisher smoke test."""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from uavrange import anti_fetch as source


class AntiFetchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)

    def test_rejects_wrong_or_partial_archive(self):
        bad = self.cache / "bad.zip"
        bad.touch()
        with self.assertRaisesRegex(ValueError, "unmodified"):
            with source.AntiSource(self.cache, bad):
                self.fail("must not enter")

    def test_rejects_altered_extracted_annotations(self):
        (self.cache / "train").mkdir()
        (self.cache / "train" / "data_info.json").write_bytes(b"")
        with source.AntiSource(self.cache, self.cache) as src:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                src.annotations()

    def test_excludes_non_training_keys_before_image_fetch(self):
        with source.AntiSource(self.cache, None) as src:
            src._keys = {("train_seq_0004", "002858.jpg")}
            with patch.object(src, "_range") as get:
                for seq, frame in [("train_seq_0001", "002918.jpg"), ("..", "002858.jpg")]:
                    with self.assertRaisesRegex(ValueError, "outside"):
                        src.image(seq, frame)
                get.assert_not_called()

    def test_remote_cache_integrity(self):
        with source.AntiSource(self.cache, None) as src:
            key = ("train_seq_0004", "002858.jpg")
            src._keys = {key}
            src.cache.mkdir()
            index = src.cache / "images.index"
            index.touch()
            with self.assertRaisesRegex(ValueError, "directory SHA-256"):
                src.image(*key)
            name = source._IMAGES + "/".join(key)
            src._entries = {name: source._Entry(8245351074, 206700, 210525, 3840524896)}
            cached = src.cache / name
            cached.parent.mkdir(parents=True)
            cached.write_bytes(bytes(210525))
            with self.assertRaisesRegex(ValueError, "CRC"):
                src.image(*key)

    def test_range_requires_206_and_exact_size(self):
        with source.AntiSource(self.cache, None) as src:
            with patch.object(source, "urlopen") as get:
                response = get.return_value.__enter__.return_value
                response.status = 200
                with self.assertRaisesRegex(OSError, "HTTP 206"):
                    src._range(42, 5)
                response.read.assert_not_called()
                response.status = 206
                response.headers = {"Content-Range": f"bytes 42-46/{source._SIZE}"}
                response.read.return_value = b""
                with self.assertRaisesRegex(OSError, "Incomplete"):
                    src._range(42, 5)

    @unittest.skipUnless(os.environ.get("UAVRANGE_LIVE_CACHE"), "opt-in training release check")
    def test_real_training_subset(self):
        cache = Path(os.environ["UAVRANGE_LIVE_CACHE"])
        for attempt in range(2):
            with source.AntiSource(cache, None) as src:
                if attempt:
                    # A cached replay must work without the network.
                    src._range = lambda *_: self.fail("cache miss")
                self.assertEqual(len(src.annotations()), 115434813)
                first = src.image("train_seq_0004", "000583.jpg")
                self.assertEqual(
                    hashlib.sha256(first).hexdigest(),
                    "864116c369da9464b41b5a938987a2c321d6509c935d4186671e00a72c183883",
                )
                raw = src.image("train_seq_0013", "008162.jpg")
                self.assertEqual(
                    hashlib.sha256(raw).hexdigest(),
                    "ce9d53de19de76af114577e1ca636a9c87178b8e9df6b42ef9804601fa9cf1d8",
                )
                with self.assertRaisesRegex(ValueError, "outside"):
                    src.image("train_seq_0001", "002918.jpg")
