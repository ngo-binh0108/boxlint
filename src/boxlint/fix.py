"""Write a corrected copy of a dataset's label files to a new folder.

What it changes:

* drops lines that can't be used: bad numbers or field counts, bad classes,
  zero-size boxes, odd polygons, values far outside 0..1 (usually pixels);
* drops duplicate boxes (same class, IoU above the threshold), keeping the first;
* clamps boxes, polygons and keypoints that stick out of the image, or are a
  rounding error outside 0..1, back inside it.

Lines that need no change are copied exactly. Images are not copied; the
label files keep their paths relative to the dataset root, so the output can
be copied over the original labels once it has been reviewed.
"""

from __future__ import annotations

import os

from .checks import Report
from .labels import Row


class FixError(ValueError):
    pass


def _clamp(v: float) -> float:
    return min(1.0, max(0.0, v))


def _number(v: float) -> str:
    return f"{v:.6f}"


def fix_row(row: Row, dims: int | None) -> tuple[str | None, bool]:
    """Return (new text or None to drop, whether it changed)."""
    if row.drop or row.cls is None:
        return None, True
    if row.kind == "polygon":
        clamped = [_clamp(v) for v in row.values]
        if clamped == row.values:
            return row.text, False
        return " ".join([str(row.cls), *map(_number, clamped)]), True

    x1, y1, x2, y2 = row.bbox()
    cx1, cy1, cx2, cy2 = _clamp(x1), _clamp(y1), _clamp(x2), _clamp(y2)
    if cx2 - cx1 <= 0 or cy2 - cy1 <= 0:
        return None, True
    extra = row.values[4:]
    if dims is not None:
        extra = [_clamp(v) if i % dims < 2 else v for i, v in enumerate(extra)]
    box_changed = (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2)
    if not box_changed and extra == row.values[4:]:
        return row.text, False
    box = [(cx1 + cx2) / 2, (cy1 + cy2) / 2, cx2 - cx1, cy2 - cy1] if box_changed else row.values[:4]
    return " ".join([str(row.cls), *map(_number, box + extra)]), True


def write_fixed(report: Report, out_dir: str) -> dict:
    if os.path.exists(out_dir) and (not os.path.isdir(out_dir) or os.listdir(out_dir)):
        raise FixError(f"{out_dir} exists and is not an empty folder")
    root = os.path.abspath(report.dataset.root)
    dims = report.dataset.kpt_shape[1] if report.dataset.kpt_shape else None

    summary = {"files": 0, "changed_files": 0, "dropped_lines": 0, "clamped_lines": 0, "outside_root": []}
    for label in report.files:
        try:
            rel = os.path.relpath(os.path.abspath(label.path), root)
        except ValueError:  # another drive on Windows
            rel = ".."
        if rel.startswith(".."):
            summary["outside_root"].append(label.path)
            continue
        lines, changed = [], False
        for row in label.rows:
            text, row_changed = fix_row(row, dims)
            if text is None:
                summary["dropped_lines"] += 1
            else:
                lines.append(text)
                if row_changed:
                    summary["clamped_lines"] += 1
            changed |= row_changed
        target = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        summary["files"] += 1
        summary["changed_files"] += changed
    return summary
