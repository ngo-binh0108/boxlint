# boxlint

[![tests](https://github.com/ngo-binh0108/boxlint/actions/workflows/tests.yml/badge.svg)](https://github.com/ngo-binh0108/boxlint/actions/workflows/tests.yml)

Find the mistakes in a YOLO object-detection dataset before they cost you a
training run.

A box in pixels instead of fractions, a class id one past the end of `names`,
a val image that is a copy of a train image: none of these crash training.
Ultralytics prints a one-line warning, quietly leaves the image out, and you
find out days later when the mAP looks wrong. `boxlint check` lists every such
problem with its file and line, and `boxlint fix` writes a corrected copy of
the labels.

- Reads an Ultralytics `data.yaml` (split folders, `.txt` image lists, `names`
  as a list or a mapping, `kpt_shape` for pose) or a plain `images/` + `labels/` folder.
- Finds labels with the same rule as Ultralytics, so it checks exactly what
  training will read.
- Reads image sizes from file headers (PNG, JPEG with EXIF rotation, BMP, GIF,
  WebP) without decoding pixels, so it is fast. The only dependency is PyYAML.
- Doesn't train anything and needs no GPU.

## Install

```sh
pip install git+https://github.com/ngo-binh0108/boxlint
```

Python 3.10 or newer.

## Check

```console
$ boxlint check data.yaml
dataset  data.yaml
classes  2
train    4 images, 4 labelled, 0 background, 3 objects, 2 skipped by Ultralytics
val      2 images, 2 labelled, 0 background, 2 objects
sizes    small 100%, medium 0%, large 0%

E104 outside 0..1 (1)
  labels/train/street_02.txt:1: box values must be between 0 and 1; are they in pixels, not fractions?

E102 bad class (1)
  labels/train/street_03.txt:1: class 2 is not in names (classes are 0 to 1)

W205 split leak (1)
  images/val/street_09.png: same picture as images/train/street_04.png in train (a copy), so val leaks into train

W201 duplicate box (1)
  labels/train/street_01.txt:2: the same as line 1 (class 0)

W208 box past edge (1)
  labels/train/street_01.txt:3: box extends past the image edge

W203 label without image (1)
  labels/train/street_99.txt: label file has no matching image

2 error(s), 4 warning(s); 2 image(s) would be left out of Ultralytics training
```

The exit code is 1 when there are errors (or any problem, with `--strict`), so
it can guard a dataset in CI. `--json` prints everything for scripts, and
`--limit` sets how many examples are shown per problem (0 for all).

### What it looks for

| Code | Problem | Why it matters |
| --- | --- | --- |
| E101 | Line with the wrong number of values, a non-number, nan or inf, or a file that isn't UTF-8 | Ultralytics skips the image |
| E102 | Class not a whole number, negative, or not in `names` | Ultralytics skips the image |
| E103 | Box with zero or negative width or height | Usually a click mistake |
| E104 | Values outside 0..1 (often pixels instead of fractions) | Ultralytics skips the image, even for a rounding error like `1.0000004` |
| E105 | Polygon with an odd number of coordinates | Ultralytics skips the image |
| E106 | Image whose header can't be read | Corrupt or mislabelled file |
| E107 | Image listed in a `.txt` split but missing | |
| W201 | Two boxes of the same class overlapping almost completely (IoU 0.9, `--dup-iou`) | Double-labelled object |
| W202 | Box smaller than 2 px on a side (`--min-box-px`) | Too small to learn; often a stray click |
| W203 | Label file without an image | Leftover from a deleted or renamed image |
| W204 | The same image twice in one split | Extra weight on one picture |
| W205 | The same image in two splits, or two splits pointing at the same folder | Val scores measure memory, not generalisation |
| W206 | Boxes and polygons in one file | Ultralytics reads every line as a polygon once one is, so box lines become wrong 2-point shapes |
| W207 | Class in `names` with no objects | Wrong `names`, or missing data |
| W208 | Box extending past the image edge | Training clips it; the label is probably off |
| W209 | Class in train with no val objects | Its mAP can't be measured |

Duplicate images (W204, W205) are found by file contents, so renamed copies
are caught too. `--no-hash` skips reading every image for a quicker check.

## Fix

```console
$ boxlint fix data.yaml -o fixed-labels
wrote    6 label files to fixed-labels
changed  3 files: 3 lines dropped, 1 clamped
images are not copied; review the output, then copy it over the original labels
```

`fix` writes every label file to a new, empty folder, keeping its path
relative to the dataset root. It drops lines that can't be used (E101, E102,
E103, E105, values far outside 0..1), drops duplicate boxes (keeping the first),
and clamps boxes, polygons and keypoints that stick out of the image back
inside it. Lines that need no change are copied exactly. It never changes the
original files.

It doesn't guess: a box in pixels is dropped, not converted, and tiny boxes,
leaks and missing classes are left for you to decide.

## Development

```sh
pip install -e ".[test]"
pytest
```

The tests build real images and small datasets with each kind of mistake. The
header reader is checked against Pillow, including JPEGs rotated by EXIF.

## License

MIT
