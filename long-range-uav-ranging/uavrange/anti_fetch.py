"""Read only AntiUAV3D-real training data from the pinned ZIP or an extracted root.

The archive uses ZIP64 offsets. The constants below come from the publisher's
ZIP directory and local headers. Check the directory slice before trusting any
offset. Its trainval/images index includes validation names, so additionally
require membership of every requested image in the verified training JSON.
Remote downloads resume at file boundaries and never fall back to full GETs.
"""

import hashlib
import os
import re
import struct
import tempfile
import zlib
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request, urlopen

REVISION = "0c79a70bf2ce91c357534d9e2966049fad0e10b0"
TRAIN_SHA256 = "b24a69378a895f7ff3e9a4f2a2e8f9660447bdb76a68a12320713ce21da19f50"
_URL = f"https://huggingface.co/datasets/stanginch/AntiUAV3D/resolve/{REVISION}/AntiUAV3D.zip"
_SIZE = 24_898_890_976
_INDEX = (24_884_259_419, 14_631_214)
_INDEX_SHA = "f0a0fd6f6ad437126b973bcef26caeca54757923e98c35463f1ff42eec7d8e33"
_TRAIN = "train/data_info.json"
_IMAGES = "trainval/images/"


class _Entry(NamedTuple):
    offset: int
    packed: int
    length: int
    crc: int


_JSON = _Entry(4_734_592_104, 9_756_564, 115_434_813, 2_305_767_625)


def _check(data: bytes, e: _Entry) -> None:
    if len(data) != e.length or zlib.crc32(data) != e.crc:
        raise ValueError("AntiUAV3D size or CRC mismatch")


def _index(data: bytes) -> dict[str, _Entry]:
    if hashlib.sha256(data).hexdigest() != _INDEX_SHA:
        raise ValueError("AntiUAV3D image directory SHA-256 mismatch")
    entries = {}
    i = 0
    while i < len(data):
        sig, _, _, flags, method, _, _, crc, csize, size, n, x, k, _, _, _, pos = (
            struct.unpack_from("<4s6H3I5H2I", data, i)
        )
        name = data[i + 46 : i + 46 + n].decode("ascii")
        i += 46 + n + x + k
        if name.endswith("/"):
            continue
        # For this release the last ZIP64 extra field contains only the offset.
        tag, length, offset = struct.unpack_from("<HHQ", data, i - 12)
        if (sig, flags, method, pos, tag, length, k) != (
            b"PK\x01\x02",
            8,
            8,
            0xFFFFFFFF,
            1,
            8,
            0,
        ) or not name.startswith("AntiUAV3D/" + _IMAGES):
            raise ValueError("Unexpected AntiUAV3D ZIP64 directory layout")
        entries[name.removeprefix("AntiUAV3D/")] = _Entry(offset, csize, size, crc)
    if i != len(data) or len(entries) != 103_749:
        raise ValueError("Incomplete AntiUAV3D image index")
    return entries


def _save(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


class AntiSource:
    """Use with a context manager. local=None downloads just the files requested."""

    def __init__(self, cache: Path, local: Path | None):
        self.cache = Path(cache) / REVISION
        self.local = Path(local) if local is not None else None
        self._zip = None
        self._entries = None
        self._keys = None

    def __enter__(self):
        if self.local is not None:
            if self.local.is_file():
                if self.local.stat().st_size != _SIZE:
                    raise ValueError("Expected the unmodified AntiUAV3D.zip")
                self._zip = self.local.open("rb")
            elif not (self.local / _TRAIN).is_file():
                raise FileNotFoundError(self.local / _TRAIN)
        return self

    def __exit__(self, *_):
        if self._zip is not None:
            self._zip.close()

    def _range(self, start: int, size: int) -> bytes:
        if start < 0 or size <= 0 or start + size > _SIZE:
            raise ValueError("Out-of-bounds range")
        if self._zip is not None:
            self._zip.seek(start)
            data = self._zip.read(size)
        elif self.local is None:
            span = f"{start}-{start + size - 1}"
            req = Request(_URL, headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"})
            with urlopen(req, timeout=120) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {span}/{_SIZE}"
                ):
                    raise OSError("Expected HTTP 206 with the requested Content-Range")
                data = response.read(size + 1)
        else:
            raise RuntimeError("Use AntiSource as a context manager")
        if len(data) != size:
            raise OSError("Incomplete or oversized AntiUAV3D byte range")
        return data

    def _member(self, name: str, entry: _Entry) -> bytes:
        # Pinned release has 32 local extra bytes after each filename.
        expected = ("AntiUAV3D/" + name).encode("ascii")
        start = 30 + len(expected) + 32
        data = self._range(entry.offset, start + entry.packed)
        sig, _, flags, method = struct.unpack_from("<4s3H", data)
        n, x = struct.unpack_from("<HH", data, 26)
        if (sig, flags, method, n, x) != (b"PK\x03\x04", 8, 8, len(expected), 32) or data[
            30 : 30 + n
        ] != expected:
            raise ValueError(f"ZIP header or path mismatch for {name}")
        decoder = zlib.decompressobj(-15)
        raw = decoder.decompress(data[start:], entry.length + 1)
        if not decoder.eof or decoder.unused_data:
            raise ValueError(f"Invalid deflate stream for {name}")
        _check(raw, entry)
        return raw

    def _file(self, name: str, entry: _Entry) -> bytes:
        if self.local is not None and self._zip is None:
            return (self.local / name).read_bytes()
        path = self.cache / name
        if self.local is None and path.is_file():
            raw = path.read_bytes()
            _check(raw, entry)
            return raw
        raw = self._member(name, entry)
        if self.local is None:
            _save(path, raw)
        return raw

    def annotations(self) -> bytes:
        raw = self._file(_TRAIN, _JSON)
        if hashlib.sha256(raw).hexdigest() != TRAIN_SHA256:
            raise ValueError("AntiUAV3D training JSON SHA-256 mismatch")
        # Only on this exact hashed release. Avoid a second full JSON object tree.
        if self._keys is None:
            pattern = rb'"frame_id": "(\d{6}\.jpg)",\s*"seq_id": "(train_seq_\d{4})"'
            self._keys = {(s.decode(), f.decode()) for f, s in re.findall(pattern, raw)}
            if len(self._keys) != 81_831:
                raise ValueError("Incomplete AntiUAV3D training file list")
        return raw

    def image(self, seq_id: str, frame_id: str) -> bytes:
        if self._keys is None:
            self.annotations()
        if (seq_id, frame_id) not in self._keys:
            raise ValueError("Image is outside the AntiUAV3D training manifest")
        name = f"{_IMAGES}{seq_id}/{frame_id}"
        if self.local is not None and self._zip is None:
            # No ZIP directory is available in extracted mode.
            return (self.local / name).read_bytes()
        if self._entries is None:
            path = self.cache / "images.index"
            cached = self.local is None and path.is_file()
            data = path.read_bytes() if cached else self._range(*_INDEX)
            self._entries = _index(data)
            if self.local is None and not cached:
                _save(path, data)
        return self._file(name, self._entries[name])
