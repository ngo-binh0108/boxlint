"""Read an image's width and height from its header, without decoding pixels.

Supports PNG, JPEG (including the EXIF orientation that rotates it on screen),
BMP, GIF and WebP. Labels are relative to the image as displayed, so a JPEG
whose EXIF says "rotate 90 degrees" reports its width and height swapped.
"""

from __future__ import annotations

import struct

__all__ = ["ImageError", "SIZED_FORMATS", "read_size"]

SIZED_FORMATS = (".png", ".jpg", ".jpeg", ".mpo", ".bmp", ".gif", ".webp")
_ROTATED = {5, 6, 7, 8}  # EXIF orientations that swap width and height


class ImageError(ValueError):
    """The file's header can't be read as an image."""


def read_size(path: str) -> tuple[int, int]:
    """Return (width, height) as displayed."""
    with open(path, "rb") as f:
        head = f.read(32)
        if head.startswith(b"\x89PNG\r\n\x1a\n"):
            size = _png(head)
        elif head.startswith(b"\xff\xd8"):
            size = _jpeg(f)
        elif head[:6] in (b"GIF87a", b"GIF89a"):
            size = struct.unpack("<HH", head[6:10])
        elif head.startswith(b"BM"):
            size = _bmp(head)
        elif head.startswith(b"RIFF") and head[8:12] == b"WEBP":
            size = _webp(head)
        else:
            raise ImageError("not a PNG, JPEG, BMP, GIF or WebP file")
    width, height = (int(n) for n in size)
    if width <= 0 or height <= 0:
        raise ImageError(f"the header says the image is {width}x{height}")
    return width, height


def _png(head: bytes) -> tuple[int, int]:
    if head[12:16] != b"IHDR":
        raise ImageError("PNG without an IHDR chunk")
    return struct.unpack(">II", head[16:24])


def _bmp(head: bytes) -> tuple[int, int]:
    if len(head) < 26:
        raise ImageError("truncated BMP header")
    (dib_size,) = struct.unpack("<I", head[14:18])
    if dib_size == 12:
        return struct.unpack("<HH", head[18:22])
    width, height = struct.unpack("<ii", head[18:26])
    return width, abs(height)  # a negative height means the rows are stored top-down


def _webp(head: bytes) -> tuple[int, int]:
    chunk = head[12:16]
    if chunk == b"VP8 ":
        if head[23:26] != b"\x9d\x01\x2a":
            raise ImageError("bad WebP VP8 frame")
        width, height = struct.unpack("<HH", head[26:30])
        return width & 0x3FFF, height & 0x3FFF
    if chunk == b"VP8L":
        if head[20] != 0x2F:
            raise ImageError("bad WebP VP8L signature")
        b = head[21:25]
        width = 1 + (b[0] | (b[1] & 0x3F) << 8)
        height = 1 + (b[1] >> 6 | b[2] << 2 | (b[3] & 0x0F) << 10)
        return width, height
    if chunk == b"VP8X":
        width = 1 + int.from_bytes(head[24:27], "little")
        height = 1 + int.from_bytes(head[27:30], "little")
        return width, height
    raise ImageError(f"unknown WebP chunk {chunk!r}")


def _jpeg(f) -> tuple[int, int]:
    f.seek(2)
    orientation = 1
    while True:
        byte = f.read(1)
        while byte and byte != b"\xff":  # skip junk between segments
            byte = f.read(1)
        while byte == b"\xff":  # skip fill bytes
            byte = f.read(1)
        if not byte:
            raise ImageError("JPEG ended before its size (SOF) marker")
        marker = byte[0]
        if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
            continue  # markers without a length
        if marker == 0xD9:
            raise ImageError("JPEG has no size (SOF) marker")
        raw = f.read(2)
        if len(raw) < 2:
            raise ImageError("truncated JPEG segment")
        (length,) = struct.unpack(">H", raw)
        if length < 2:
            raise ImageError("bad JPEG segment length")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            data = f.read(5)
            if len(data) < 5:
                raise ImageError("truncated JPEG SOF segment")
            height, width = struct.unpack(">HH", data[1:5])
            if orientation in _ROTATED:
                width, height = height, width
            return width, height
        if marker == 0xE1:
            orientation = _exif_orientation(f.read(length - 2)) or orientation
        else:
            f.seek(length - 2, 1)


def _exif_orientation(segment: bytes) -> int | None:
    if not segment.startswith(b"Exif\x00\x00"):
        return None
    tiff = segment[6:]
    order = {b"II": "<", b"MM": ">"}.get(tiff[:2])
    if order is None or len(tiff) < 8:
        return None
    (ifd,) = struct.unpack(order + "I", tiff[4:8])
    if ifd + 2 > len(tiff):
        return None
    (count,) = struct.unpack(order + "H", tiff[ifd:ifd + 2])
    for i in range(count):
        entry = tiff[ifd + 2 + 12 * i: ifd + 14 + 12 * i]
        if len(entry) < 12:
            return None
        tag, kind = struct.unpack(order + "HH", entry[:4])
        if tag == 0x0112 and kind == 3:  # Orientation, SHORT
            return struct.unpack(order + "H", entry[8:10])[0]
    return None
