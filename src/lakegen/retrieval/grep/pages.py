"""Search the raw pages of a Parquet column chunk for a regex's required literals.

A column chunk is a dictionary page followed by data pages. The dictionary
page and the plain data pages hold the cells' bytes contiguously, so a cell
containing a literal means the decompressed page contains it too. Data pages
that hold dictionary indices are never read: they can only match when the
dictionary does. A chunk whose pages lack the literals cannot match and is
not decoded.

Pages are walked by hand because no Parquet reader exposes them: the page
header is a Thrift compact struct, of which only the sizes and the encoding
are read.
"""

from __future__ import annotations

import ctypes
import os

import numpy as np
import pyarrow as pa

from lakegen.retrieval.grep.literals import Literals

# Under (?i), k and s also match U+212A (Kelvin) and U+017F (long s), which
# ASCII folding never produces: a page holding either is always a candidate.
_FOLD_ESCAPES = (b"\xe2\x84\xaa", b"\xc5\xbf")

# PageHeader fields: 1 type, 2 uncompressed size, 3 compressed size, 5 data page
# header (2 encoding), 8 data page header v2 (4 encoding, 5 and 6 level bytes,
# 7 is_compressed).
_PAGE_FIELDS = {1: None, 2: None, 3: None, 5: {2: None}, 8: {4: None, 5: None, 6: None, 7: None}}
_DATA_PAGE, _DICTIONARY_PAGE, _DATA_PAGE_V2 = 0, 2, 3
_INDEX_ENCODINGS = (2, 8)  # PLAIN_DICTIONARY, RLE_DICTIONARY
_CONTIGUOUS_ENCODINGS = (0, 6)  # PLAIN, DELTA_LENGTH_BYTE_ARRAY

_WHOLE_CHUNK = 256 * 1024  # a chunk up to this size is read in one go
_HEADER_GUESS = 512  # first read of a page header; grown when the header is longer

# glibc's memmem searches at about 10 GB/s, bytes.find at 2.5.
_memmem = ctypes.CDLL(None).memmem
_memmem.restype = ctypes.c_void_p
_memmem.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]

_codecs: dict[str, pa.Codec] = {}


def _varint(buffer, position: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = buffer[position]
        position += 1
        result |= (byte & 0x7F) << shift
        if byte < 0x80:
            return result, position
        shift += 7


def _skip(buffer, position: int, kind: int) -> int:
    """The position after a Thrift compact value of type ``kind``."""
    if kind in (1, 2):
        return position
    if kind == 3:
        return position + 1
    if kind in (4, 5, 6):
        while buffer[position] >= 0x80:
            position += 1
        return position + 1
    if kind == 7:
        return position + 8
    if kind == 8:
        length, position = _varint(buffer, position)
        return position + length
    if kind in (9, 10):
        head = buffer[position]
        position += 1
        count, element = head >> 4, head & 15
        if count == 15:
            count, position = _varint(buffer, position)
        for _ in range(count):
            position = position + 1 if element in (1, 2) else _skip(buffer, position, element)
        return position
    if kind == 12:
        return _struct(buffer, position, None)[1]
    raise ValueError(f"unexpected Thrift type {kind} in a page header")


def _struct(buffer, position: int, wanted: dict | None) -> tuple[dict, int]:
    """Read a Thrift compact struct, keeping the int, bool and struct fields in ``wanted``."""
    out: dict = {}
    field_id = 0
    while True:
        head = buffer[position]
        position += 1
        if head == 0:
            return out, position
        delta, kind = head >> 4, head & 15
        if delta:
            field_id += delta
        else:
            zigzag, position = _varint(buffer, position)
            field_id = (zigzag >> 1) ^ -(zigzag & 1)
        if wanted is not None and field_id in wanted:
            if kind in (4, 5, 6):
                zigzag, position = _varint(buffer, position)
                out[field_id] = (zigzag >> 1) ^ -(zigzag & 1)
                continue
            if kind in (1, 2):
                out[field_id] = kind == 1
                continue
            if kind == 12:
                out[field_id], position = _struct(buffer, position, wanted[field_id])
                continue
        position = _skip(buffer, position, kind)


class _Chunk:
    """A column chunk read on demand, so skipped pages never leave the disk."""

    def __init__(self, descriptor: int, start: int, size: int) -> None:
        self.descriptor, self.start, self.size = descriptor, start, size
        self.whole = os.pread(descriptor, size, start) if size <= _WHOLE_CHUNK else None

    def header(self, position: int) -> tuple[dict, int]:
        """The page header at ``position`` and the position of the page body."""
        if self.whole is not None:
            return _struct(self.whole, position, _PAGE_FIELDS)
        wanted = _HEADER_GUESS
        while True:
            left = self.size - position
            head = os.pread(self.descriptor, min(wanted, left), self.start + position)
            try:
                fields, length = _struct(head, 0, _PAGE_FIELDS)
                return fields, position + length
            except IndexError:
                # A header carries the page's min and max values, which can be long.
                if wanted >= left:
                    raise
                wanted *= 8

    def text(self, position: int, compressed: int, uncompressed: int, codec: str) -> bytes:
        """The decompressed bytes of the page body at ``position``."""
        if self.whole is not None:
            body = memoryview(self.whole)[position : position + compressed]
        else:
            body = os.pread(self.descriptor, compressed, self.start + position)
        if codec == "UNCOMPRESSED":
            return bytes(body)
        decoder = _codecs.get(codec)
        if decoder is None:
            decoder = _codecs[codec] = pa.Codec(codec.lower())
        return decoder.decompress(body, decompressed_size=uncompressed, asbytes=True)


def _holds(raw: bytes, literals: Literals) -> bool:
    """Whether the page bytes hold every literal of one alternative."""
    alternatives, fold = literals
    size = len(raw)
    text: bytes | int = raw
    if fold:
        if not raw.isascii() and any(raw.find(escape) >= 0 for escape in _FOLD_ESCAPES):
            return True
        # Setting bit 0x20 lowers ASCII letters; it also merges a few other
        # bytes, which can only add candidates.
        folded = np.frombuffer(raw, np.uint8) | 0x20
        text = folded.ctypes.data
    return any(
        all(_memmem(text, size, literal, len(literal)) for literal in alternative)
        for alternative in alternatives
    )


def chunk_may_match(descriptor: int, start: int, size: int, codec: str, literals: Literals) -> bool:
    """Whether a column chunk can hold a match, judged on its raw pages.

    Args:
        descriptor: The open file.
        start: The offset of the chunk's first page.
        size: The chunk's compressed size.
        codec: The chunk's compression, as pyarrow names it.
        literals: The regex's required literals.

    Returns:
        False only when no page of the chunk holds the literals. A page in an
        encoding that does not keep cells contiguous counts as a candidate.
    """
    chunk = _Chunk(descriptor, start, size)
    position = 0
    in_dictionary: bool | None = None
    while position < size:
        fields, position = chunk.header(position)
        kind, uncompressed, compressed = fields[1], fields[2], fields[3]
        body, position = position, position + compressed
        if kind == _DICTIONARY_PAGE:
            in_dictionary = _holds(chunk.text(body, compressed, uncompressed, codec), literals)
            continue
        if kind not in (_DATA_PAGE, _DATA_PAGE_V2):
            continue
        v2 = fields.get(8)
        encoding = v2[4] if v2 is not None else fields[5][2]
        if encoding in _INDEX_ENCODINGS:
            if in_dictionary is not False:
                return True
            continue
        if encoding not in _CONTIGUOUS_ENCODINGS:
            return True
        if v2 is None:
            raw = chunk.text(body, compressed, uncompressed, codec)
        else:
            # A v2 page keeps its levels uncompressed in front of the values.
            levels = v2.get(5, 0) + v2.get(6, 0)
            raw = chunk.text(
                body + levels,
                compressed - levels,
                uncompressed - levels,
                codec if v2.get(7, True) else "UNCOMPRESSED",
            )
        if _holds(raw, literals):
            return True
    return False
