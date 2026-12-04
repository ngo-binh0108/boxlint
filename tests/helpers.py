"""Build tiny images and YOLO datasets for the tests."""

from __future__ import annotations

import os
import struct
import zlib


def png_bytes(width: int, height: int, shade: int = 0) -> bytes:
    """A real grey PNG (decodable by any viewer)."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = b"".join(b"\x00" + bytes([shade]) * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


def write_png(path, width=100, height=50, shade=0) -> str:
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png_bytes(width, height, shade))
    return str(path)


def write_text(path, text: str) -> str:
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return str(path)


def make_dataset(root, items: dict, names=("cat", "dog"), extra_yaml: str = "") -> str:
    """items: {"train/a": label text or None, ...}; images are 100x50 PNGs.

    Each image gets a different shade unless the key ends with "=<n>", which
    sets the shade so tests can make duplicate files on purpose.
    """
    splits = set()
    for index, (key, label) in enumerate(items.items()):
        name, _, shade = key.partition("=")
        split, stem = name.split("/")
        splits.add(split)
        write_png(os.path.join(root, "images", split, stem + ".png"),
                  shade=int(shade) if shade else 10 + index)
        if label is not None:
            write_text(os.path.join(root, "labels", split, stem + ".txt"), label)
    lines = [f"path: {root}"] + [f"{s}: images/{s}" for s in sorted(splits)]
    lines.append("names:")
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    return write_text(os.path.join(root, "data.yaml"), "\n".join(lines) + "\n" + extra_yaml)
