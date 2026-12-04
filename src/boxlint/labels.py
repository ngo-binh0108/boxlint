"""Parse and check one YOLO label file.

A line is ``class x_center y_center width height`` (a box), ``class x1 y1 x2 y2
...`` (a polygon, three points or more), or, for pose datasets, a box followed
by keypoints. All coordinates are fractions of the image size.

Each problem is reported against its line. ``skips_image`` marks the problems
that make Ultralytics treat the whole image as corrupt and leave it out of
training, which is easy to miss in its log.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

EDGE_TOLERANCE = 1e-3


@dataclass
class Issue:
    code: str
    path: str
    message: str
    line: int | None = None
    skips_image: bool = False

    @property
    def severity(self) -> str:
        return {"E": "error", "W": "warning", "I": "info"}[self.code[0]]


@dataclass
class Row:
    line: int
    text: str
    cls: int | None = None
    values: list[float] = field(default_factory=list)
    kind: str = "invalid"  # box, polygon, pose or invalid
    drop: bool = False  # set by checks: the fixer leaves this line out

    def bbox(self) -> tuple[float, float, float, float]:
        """(x1, y1, x2, y2) of the box, or of the polygon's points."""
        if self.kind == "polygon":
            xs, ys = self.values[0::2], self.values[1::2]
            return min(xs), min(ys), max(xs), max(ys)
        x, y, w, h = self.values[:4]
        return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def iou(a: tuple, b: tuple) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def parse_line(number: int, text: str, path: str, class_count: int | None,
               kpt_shape: tuple[int, int] | None) -> tuple[Row, list[Issue]]:
    row = Row(number, text)
    issues: list[Issue] = []

    def problem(code, message, skips=False):
        issues.append(Issue(code, path, message, number, skips))
        row.drop = True

    tokens = text.split()
    try:
        numbers = [float(t) for t in tokens]
    except ValueError:
        bad = next(t for t in tokens if not _is_number(t))
        problem("E101", f"{bad!r} is not a number", skips=True)
        return row, issues
    if any(not math.isfinite(n) for n in numbers):
        problem("E101", "contains nan or inf", skips=True)
        return row, issues

    count = len(numbers) - 1
    if kpt_shape is not None:
        expected = 4 + kpt_shape[0] * kpt_shape[1]
        if count != expected:
            problem("E101", f"expected {expected + 1} values for kpt_shape {list(kpt_shape)}, got {count + 1}",
                    skips=True)
            return row, issues
        row.kind = "pose"
    elif count == 4:
        row.kind = "box"
    elif count >= 6 and count % 2 == 0:
        row.kind = "polygon"
    elif count > 6:
        problem("E105", f"a polygon needs pairs of x y, but this line has {count} coordinates", skips=True)
        return row, issues
    else:
        problem("E101", f"expected 5 values (class x y w h), got {count + 1}", skips=True)
        return row, issues

    cls = numbers[0]
    row.values = numbers[1:]
    if cls != int(cls):
        problem("E102", f"class {tokens[0]} is not a whole number")
        return row, issues
    row.cls = int(cls)
    if row.cls < 0:
        problem("E102", f"class {row.cls} is negative", skips=True)
    elif class_count is not None and row.cls >= class_count:
        problem("E102", f"class {row.cls} is not in names (classes are 0 to {class_count - 1})", skips=True)

    if row.kind in ("box", "pose"):
        x, y, w, h = row.values[:4]
        if w <= 0 or h <= 0:
            problem("E103", f"box has zero or negative size (w={w:g}, h={h:g})")
        if any(v < 0 or v > 1 for v in (x, y, w, h)):
            if _rounding(x, y, w, h):
                issues.append(Issue("E104", path, "box value is a hair outside 0 to 1 (rounding); "
                                    "Ultralytics still skips the image, fix clamps it", number, True))
            else:
                problem("E104", "box values must be between 0 and 1; are they in pixels, not fractions?",
                        skips=True)
        elif w > 0 and h > 0:
            x1, y1, x2, y2 = row.bbox()
            if min(x1, y1) < -EDGE_TOLERANCE or max(x2, y2) > 1 + EDGE_TOLERANCE:
                issues.append(Issue("W208", path, "box extends past the image edge", number))
        if row.kind == "pose":
            dims = kpt_shape[1]
            points = row.values[4:]
            xy = [v for i, v in enumerate(points) if i % dims < 2]
            if any(v < 0 or v > 1 for v in xy):
                problem("E104", "keypoint x y must be between 0 and 1", skips=True)
    else:
        if any(v < 0 or v > 1 for v in row.values):
            if _rounding(*row.values):
                issues.append(Issue("E104", path, "polygon point is a hair outside 0 to 1 (rounding); "
                                    "Ultralytics still skips the image, fix clamps it", number, True))
            else:
                problem("E104", "polygon points must be between 0 and 1; are they in pixels?", skips=True)
    return row, issues


def _rounding(*values: float) -> bool:
    return all(-EDGE_TOLERANCE <= v <= 1 + EDGE_TOLERANCE for v in values)


def _is_number(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def check_file(path: str, class_count: int | None, image_size: tuple[int, int] | None,
               kpt_shape: tuple[int, int] | None = None, min_box_px: float = 2.0,
               dup_iou: float = 0.9) -> tuple[list[Row], list[Issue]]:
    try:
        with open(path, encoding="utf-8-sig") as f:
            lines = f.read().splitlines()
    except UnicodeDecodeError:
        return [], [Issue("E101", path, "not UTF-8 text", skips_image=True)]

    rows: list[Row] = []
    issues: list[Issue] = []
    for number, text in enumerate(lines, 1):
        if not text.strip():
            continue
        row, found = parse_line(number, text, path, class_count, kpt_shape)
        rows.append(row)
        issues += found

    valid = [r for r in rows if not r.drop]
    kinds = {r.kind for r in valid}
    if {"box", "polygon"} <= kinds:
        issues.append(Issue(
            "W206", path,
            "mixes boxes and polygons; once any line is a polygon, Ultralytics reads every line as one, "
            "so the box lines turn into wrong 2-point shapes",
        ))

    if image_size is not None:
        width, height = image_size
        for r in valid:
            x1, y1, x2, y2 = r.bbox()
            pw, ph = (x2 - x1) * width, (y2 - y1) * height
            if 0 < min(pw, ph) < min_box_px:
                issues.append(Issue("W202", path, f"box is only {pw:.1f}x{ph:.1f} px", r.line))

    for i, a in enumerate(valid):
        for b in valid[:i]:
            if a.cls == b.cls and not b.drop and iou(a.bbox(), b.bbox()) >= dup_iou:
                same = a.text.split() == b.text.split()
                what = "the same as" if same else "almost the same box as"
                issues.append(Issue("W201", path, f"{what} line {b.line} (class {a.cls})", a.line))
                a.drop = True
                break
    return rows, issues
