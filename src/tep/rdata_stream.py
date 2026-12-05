"""Streaming reader for the TEP .RData files.

Why: TEP_Faulty_Testing.RData holds a 9.6M x 55 data.frame (4.2 GB as float64). Generic
readers (pyreadr, rdata) materialise the whole table and peak well above 15 GB of RAM.
An .RData file is just a gzip'd XDR stream in which a data.frame is stored column by
column, so we can decompress once, read one column at a time, and keep only the rows we
need. Peak memory is then ~ one column plus the output array.

Only the subset of the R serialization format used by these files is supported:
a single data.frame whose columns are plain numeric (REALSXP) or integer (INTSXP) vectors.
"""
from __future__ import annotations

import bz2
import gzip
import lzma
import struct
from pathlib import Path

import numpy as np

REALSXP, INTSXP, VECSXP, LISTSXP, SYMSXP, CHARSXP = 14, 13, 19, 2, 1, 9
HAS_ATTR, HAS_TAG = 1 << 9, 1 << 10


def _open(path: Path):
    magic = open(path, "rb").read(6)
    if magic[:2] == b"\x1f\x8b":
        return gzip.open(path, "rb")
    if magic[:3] == b"BZh":
        return bz2.open(path, "rb")
    if magic[:5] == b"\xfd7zXZ":
        return lzma.open(path, "rb")
    return open(path, "rb")


class _Reader:
    def __init__(self, fh):
        self.fh = fh

    def int(self) -> int:
        return struct.unpack(">i", self.fh.read(4))[0]

    def length(self) -> int:
        n = self.int()
        if n == -1:  # long vector: two 32-bit words
            hi, lo = self.int(), self.int()
            n = (hi << 32) + lo
        return n

    def array(self, sxptype: int, n: int, chunk: int = 1 << 22) -> np.ndarray:
        dt = np.dtype(">f8") if sxptype == REALSXP else np.dtype(">i4")
        out = np.empty(n, dt.newbyteorder("="))
        for i in range(0, n, chunk):
            m = min(chunk, n - i)
            out[i:i + m] = np.frombuffer(self.fh.read(m * dt.itemsize), dt)
        return out


def iter_columns(path: str | Path):
    """Yield (column_index, numpy_array) for each column of the data.frame in `path`."""
    with _open(Path(path)) as fh:
        if fh.read(5) not in (b"RDX2\n", b"RDX3\n"):
            raise ValueError("not an RData (RDX2/RDX3) file")
        if fh.read(2) != b"X\n":
            raise ValueError("only XDR (binary) RData files are supported")
        r = _Reader(fh)
        version = r.int()
        r.int(), r.int()  # writer / min reader version
        if version == 3:
            r.fh.read(r.int())  # native encoding string
        flags = r.int()
        if flags & 0xFF != LISTSXP or not flags & HAS_TAG:
            raise ValueError("unexpected top-level object")
        if r.int() & 0xFF != SYMSXP:
            raise ValueError("expected object name symbol")
        r.int()  # CHARSXP flags
        r.fh.read(r.int())  # object name
        flags = r.int()
        if flags & 0xFF != VECSXP:
            raise ValueError("top-level object is not a data.frame/list")
        n_cols = r.length()
        for j in range(n_cols):
            cflags = r.int()
            t = cflags & 0xFF
            if t not in (REALSXP, INTSXP) or cflags & HAS_ATTR:
                raise ValueError(f"column {j}: unsupported SEXP type {t} / attributes")
            yield j, r.array(t, r.length())
