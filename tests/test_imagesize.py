import struct

import pytest
from helpers import write_png

from boxlint.imagesize import ImageError, read_size


def test_png(tmp_path):
    assert read_size(write_png(tmp_path / "a.png", 123, 45)) == (123, 45)


def jpeg_header(width, height, orientation=None, order="<"):
    segments = b""
    if orientation is not None:
        mark = b"II" if order == "<" else b"MM"
        tiff = mark + struct.pack(order + "HI", 42, 8) + struct.pack(order + "H", 1)
        tiff += struct.pack(order + "HHI", 0x0112, 3, 1) + struct.pack(order + "HH", orientation, 0)
        tiff += struct.pack(order + "I", 0)
        app1 = b"Exif\x00\x00" + tiff
        segments += b"\xff\xe1" + struct.pack(">H", len(app1) + 2) + app1
    sof = struct.pack(">BHHB", 8, height, width, 3) + b"\x01\x11\x00" * 3
    segments += b"\xff\xc0" + struct.pack(">H", len(sof) + 2) + sof
    return b"\xff\xd8" + segments + b"\xff\xd9"


@pytest.mark.parametrize("orientation, expected", [(None, (640, 480)), (1, (640, 480)),
                                                   (6, (480, 640)), (8, (480, 640)), (3, (640, 480))])
@pytest.mark.parametrize("order", ["<", ">"])
def test_jpeg_with_exif_orientation(tmp_path, orientation, expected, order):
    path = tmp_path / "a.jpg"
    path.write_bytes(jpeg_header(640, 480, orientation, order))
    assert read_size(str(path)) == expected


def test_gif_and_bmp(tmp_path):
    gif = tmp_path / "a.gif"
    gif.write_bytes(b"GIF89a" + struct.pack("<HH", 30, 20) + b"\x00" * 22)
    assert read_size(str(gif)) == (30, 20)
    bmp = tmp_path / "a.bmp"
    bmp.write_bytes(b"BM" + b"\x00" * 12 + struct.pack("<Iii", 40, 64, -32) + b"\x00" * 10)
    assert read_size(str(bmp)) == (64, 32)  # negative height = top-down rows


def test_not_an_image(tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(b"this is text, not a picture")
    with pytest.raises(ImageError, match="not a PNG"):
        read_size(str(path))
    truncated = tmp_path / "b.jpg"
    truncated.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF")
    with pytest.raises(ImageError):
        read_size(str(truncated))


def test_matches_pillow_on_real_files(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    for ext, mode in [("jpg", "RGB"), ("png", "RGBA"), ("webp", "RGB"), ("bmp", "RGB"), ("gif", "P")]:
        path = tmp_path / f"real.{ext}"
        Image.new(mode, (37, 21)).save(path)
        assert read_size(str(path)) == (37, 21), ext
    lossless = tmp_path / "lossless.webp"
    Image.new("RGBA", (300, 7)).save(lossless, lossless=True)
    assert read_size(str(lossless)) == (300, 7)

    rotated = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (40, 10)).save(rotated, exif=exif)
    from PIL import ImageOps
    with Image.open(rotated) as im:
        shown = ImageOps.exif_transpose(im).size
    assert read_size(str(rotated)) == shown == (10, 40)
