"""Move a model's weights out of its .onnx into a file beside it.

ONNX Runtime reads a one-file model into memory and keeps that copy next to the
one it computes with. Weights in a file of their own are mapped instead, and
dropped once used: about 280 MB less for Parakeet, at the same speed and with
the same text, since not a byte of them changes. sherpa-onnx's own archives
have come this way since 2026-12-25 (k2-fsa/sherpa-onnx#4558); the files on
Hugging Face, and models downloaded before that, have not.

An .onnx is a protobuf message, and only its outline matters here: the model
holds a graph (field 7), the graph its weights (field 5), each with its bytes
in `raw_data` (field 9). So this needs no `onnx` package.
"""
from __future__ import annotations

import contextlib
import logging
import mmap
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

log = logging.getLogger(__name__)

_GRAPH, _INITIALIZER = 7, 5                      # ModelProto.graph, GraphProto.initializer
_TYPE, _RAW, _EXTERNAL, _LOCATION = 2, 9, 13, 14   # TensorProto
# FLOAT, UINT8, INT8, FLOAT16: the weights. Integers may be shapes, which ONNX
# Runtime wants to find in the .onnx.
_WEIGHT_TYPES = (1, 2, 3, 10)
_VARINT, _I64, _BYTES, _I32 = 0, 1, 2, 5         # wire types
_MIN_TENSOR = 1024          # smaller ones stay in the .onnx, as onnx itself does it
_MIN_MODEL = 100_000_000    # below this there is too little to win
_ALIGN = 4096               # a page
_SPARE = 1_000_000_000      # left free on the disk while both copies exist
_COPY = 1 << 22


def _varint(buf, i: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = buf[i]
        i += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, i
        shift += 7
        if shift > 63:
            raise ValueError("not a protobuf message")


def _to_varint(n: int) -> bytes:
    out = bytearray()
    while n > 0x7F:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _fields(buf, start: int, end: int) -> Iterator[tuple[int, int, int, int]]:
    """(number, where the field starts, where its value starts, where it ends)
    for each field of the message in buf[start:end]."""
    i = start
    while i < end:
        at = i
        key, i = _varint(buf, i)
        wire = key & 7
        if wire == _VARINT:
            value = i
            _, i = _varint(buf, i)
        elif wire == _BYTES:
            size, value = _varint(buf, i)
            i = value + size
        elif wire in (_I64, _I32):
            value = i
            i += 8 if wire == _I64 else 4
        else:
            raise ValueError("not a protobuf message")
        if i > end:
            raise ValueError("cut short")
        yield key >> 3, at, value, i


def _field(number: int, body: bytes) -> bytes:
    return _to_varint(number << 3 | _BYTES) + _to_varint(len(body)) + body


def _entry(key: str, value: str) -> bytes:
    return _field(_EXTERNAL, _field(1, key.encode()) + _field(2, value.encode()))


class _Plan:
    """What the new .onnx consists of, and which bytes go to the weights file."""

    def __init__(self, buf, location: str):
        self.moved: list[tuple[int, int, int]] = []   # (from, to, offset in the weights file)
        self.head: list[bytes | tuple[int, int]] = []  # the .onnx: new bytes, or a span of the old
        self._offset = 0
        self._location = location
        graphs = [f for f in _fields(buf, 0, len(buf)) if f[0] == _GRAPH]
        if len(graphs) != 1:
            raise ValueError("no graph in it")
        _, at, value, end = graphs[0]
        graph: list[bytes | tuple[int, int]] = []
        for number, field_at, field_value, field_end in _fields(buf, value, end):
            tensor = self._tensor(buf, field_value, field_end) if number == _INITIALIZER else None
            graph.append((field_at, field_end) if tensor is None else _field(_INITIALIZER, tensor))
        size = sum(len(p) if isinstance(p, bytes) else p[1] - p[0] for p in graph)
        self.head = [(0, at), _to_varint(_GRAPH << 3 | _BYTES) + _to_varint(size), *graph,
                     (end, len(buf))]

    def _tensor(self, buf, start: int, end: int) -> bytes | None:
        """The tensor without its bytes, or None: it stays as it is."""
        rest, raw, kind = [], None, 0
        for number, at, value, stop in _fields(buf, start, end):
            if number == _EXTERNAL or number == _LOCATION and _varint(buf, value)[0]:
                raise ValueError("some of its weights are in another file already")
            if number == _LOCATION:
                continue   # 0, "in here": written out by some exporters
            if number == _TYPE:
                kind = _varint(buf, value)[0]
            if number == _RAW:
                raw = value, stop
            else:
                rest.append(buf[at:stop])
        if raw is None or raw[1] - raw[0] < _MIN_TENSOR or kind not in _WEIGHT_TYPES:
            return None
        offset, size = self._offset, raw[1] - raw[0]
        self.moved.append((*raw, offset))
        self._offset = -(-(offset + size) // _ALIGN) * _ALIGN
        return b"".join(rest) + _entry("location", self._location) + _entry("offset", str(offset)) \
            + _entry("length", str(size)) + _to_varint(_LOCATION << 3 | _VARINT) + b"\x01"


def _sync(f: BinaryIO) -> None:
    f.flush()
    _to_disk(f.fileno())


def _to_disk(fd: int) -> None:
    import fcntl
    os.fsync(fd)
    if (full := getattr(fcntl, "F_FULLFSYNC", None)) is not None:
        with contextlib.suppress(OSError):      # not every file system has it
            fcntl.fcntl(fd, full)   # a Mac's fsync leaves it in the drive's cache


def _write_weights(buf, plan: _Plan, path: Path) -> None:
    with open(path, "xb") as out:
        for start, end, offset in plan.moved:
            out.seek(offset)
            for i in range(start, end, _COPY):
                out.write(buf[i:min(i + _COPY, end)])
        _sync(out)
    if not _holds(path, buf, plan):
        raise OSError(f"{path.name} did not reach the disk as written")


def _holds(path: Path, buf, plan: _Plan) -> bool:
    """Whether `path` has every weight of the plan in its place."""
    with open(path, "rb") as f:
        for start, end, offset in plan.moved:
            f.seek(offset)
            for i in range(start, end, _COPY):
                want = buf[i:min(i + _COPY, end)]
                if f.read(len(want)) != want:
                    return False
    return True


def _write_head(buf, plan: _Plan, path: Path) -> None:
    with open(path, "xb") as out:
        for part in plan.head:
            if isinstance(part, bytes):
                out.write(part)
            else:
                for i in range(part[0], part[1], _COPY):
                    out.write(buf[i:min(i + _COPY, part[1])])
        _sync(out)


def worth_it(encoder: Path) -> bool:
    """Whether `encoder` is a large model with its weights in it. Not through a
    link: that leads to someone else's file."""
    try:
        return (not encoder.is_symlink() and not encoder.parent.is_symlink()
                and encoder.stat().st_size >= _MIN_MODEL)
    except OSError:
        return False


def separate(encoder: Path) -> bool:
    """Give the one-file model `encoder` a weights file. True when that was done.
    Never raises, and at every moment `encoder` is a whole model: the weights
    are in place, and compared, before the new .onnx replaces the old."""
    try:
        return _separate(encoder)
    except Exception as e:  # noqa: BLE001 — the model works as it is
        log.info("The weights of %s stay in it: %s", encoder.name, e)
        return False


def _separate(encoder: Path) -> bool:
    import fcntl
    weights = encoder.with_suffix(".weights")
    new_head, new_weights = (p.with_name(p.name + ".part") for p in (encoder, weights))
    folder = os.open(encoder.parent, os.O_RDONLY)
    try:
        # Another voiceio doing the same has the lock; it is let go on exit.
        fcntl.flock(folder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for part in (new_head, new_weights):
            part.unlink(missing_ok=True)    # of one that was stopped halfway
        try:
            with open(encoder, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
                plan = _Plan(buf, weights.name)
                if not plan.moved:
                    return False
                there = os.path.lexists(weights)
                if there and not _holds(weights, buf, plan):
                    raise OSError(f"there is another {weights.name} already")
                if not there:
                    if shutil.disk_usage(encoder.parent).free < len(buf) + _SPARE:
                        raise OSError("too little room on the disk for a second copy")
                    _write_weights(buf, plan, new_weights)
                    shutil.copymode(encoder, new_weights)
                _write_head(buf, plan, new_head)
                shutil.copymode(encoder, new_head)
                if not os.path.samestat(os.stat(encoder), os.fstat(f.fileno())):
                    raise OSError("the model was replaced meanwhile")
            if not there:
                os.replace(new_weights, weights)
            _to_disk(folder)
            os.replace(new_head, encoder)
            _to_disk(folder)
        finally:
            for part in (new_head, new_weights):
                part.unlink(missing_ok=True)
    finally:
        os.close(folder)
    log.info("The weights of %s are in %s now, for less memory", encoder.name, weights.name)
    return True
