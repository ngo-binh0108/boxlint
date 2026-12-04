"""Check a whole dataset: every label file, plus problems between files and splits."""

from __future__ import annotations

import hashlib
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .dataset import Dataset, label_path
from .imagesize import SIZED_FORMATS, ImageError, read_size
from .labels import Issue, Row, check_file

# COCO's object size buckets, by area in pixels
SMALL, MEDIUM = 32 ** 2, 96 ** 2


@dataclass
class LabelFile:
    path: str
    image: str
    split: str
    rows: list[Row]
    image_size: tuple[int, int] | None


@dataclass
class Report:
    dataset: Dataset
    issues: list[Issue] = field(default_factory=list)
    files: list[LabelFile] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def skipped_images(self) -> set[str]:
        by_label = {f.path: f.image for f in self.files}
        skipped = set()
        for issue in self.issues:
            if issue.skips_image:
                skipped.add(by_label.get(issue.path, issue.path))
        return skipped


def _sha1(path: str) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _rel(path: str, root: str) -> str:
    try:
        rel = os.path.relpath(path, root)
    except ValueError:
        return path
    return path if rel.startswith("..") else rel


def run_checks(dataset: Dataset, min_box_px: float = 2.0, dup_iou: float = 0.9,
               hash_images: bool = True) -> Report:
    report = Report(dataset)
    issues = report.issues
    class_count = dataset.class_count
    hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)
    expected_labels: set[str] = set()
    label_dirs: set[str] = set()
    split_stats: dict[str, Counter] = {}
    class_counts: dict[int, Counter] = defaultdict(Counter)
    sizes: Counter = Counter()

    owner: dict[str, str] = {}  # image path -> first split that lists it
    shared: Counter = Counter()  # (split, earlier split) -> images listed in both
    for split, images in dataset.splits.items():
        counts = Counter()
        split_stats[split] = counts
        seen: set[str] = set()
        for image in images:
            key = os.path.normcase(os.path.abspath(image))
            if key in seen:
                issues.append(Issue("W204", image, f"listed twice in {split}"))
                continue
            seen.add(key)
            counts["images"] += 1
            repeat = key in owner  # same file as in an earlier split: count it, report problems once
            if repeat:
                shared[(split, owner[key])] += 1
            else:
                owner[key] = split
            label = label_path(image)
            expected_labels.add(os.path.normcase(os.path.abspath(label)))
            label_dirs.add(os.path.dirname(label))

            if not os.path.isfile(image):
                if not repeat:
                    issues.append(Issue("E107", image, "image is listed but missing",
                                        skips_image=True))
                continue
            size = None
            if image.lower().endswith(SIZED_FORMATS):
                try:
                    size = read_size(image)
                except (ImageError, OSError) as e:
                    if not repeat:
                        issues.append(Issue("E106", image, f"can't read the image header: {e}", skips_image=True))
            if hash_images and not repeat:
                hashes[_sha1(image)].append((split, image))

            if not os.path.isfile(label) or os.path.getsize(label) == 0:
                counts["background"] += 1
                continue
            rows, found = check_file(label, class_count, size, dataset.kpt_shape, min_box_px, dup_iou)
            if not repeat:
                issues += found
                report.files.append(LabelFile(label, image, split, rows, size))
            kept = [r for r in rows if not r.drop and r.cls is not None]
            if not rows:
                counts["background"] += 1  # only blank lines
            else:
                counts["labelled"] += 1
            counts["objects"] += len(kept)
            for r in kept:
                class_counts[r.cls][split] += 1
                if size is not None:
                    x1, y1, x2, y2 = r.bbox()
                    area = (x2 - x1) * size[0] * (y2 - y1) * size[1]
                    sizes["small" if area < SMALL else "medium" if area < MEDIUM else "large"] += 1

    for (split, earlier), n in shared.items():
        total = split_stats[split]["images"]
        issues.append(Issue("W205", dataset.source,
                            f"{n} of {total} {split} images are the same files as in {earlier}, "
                            f"so {split} scores measure memory, not generalisation"))

    for group in hashes.values():
        if len(group) < 2:
            continue
        first_split, first = group[0]
        for split, image in group[1:]:
            if split != first_split:
                issues.append(Issue("W205", image, f"same picture as {_rel(first, dataset.root)} in {first_split} "
                                    f"(a copy), so {split} leaks into {first_split}"))
            else:
                issues.append(Issue("W204", image, f"same picture as {_rel(first, dataset.root)}"))

    for directory in sorted(label_dirs):
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            path = os.path.join(directory, name)
            if not name.endswith(".txt") or name == "classes.txt" or not os.path.isfile(path):
                continue
            if os.path.normcase(os.path.abspath(path)) not in expected_labels:
                issues.append(Issue("W203", path, "label file has no matching image"))

    names = dataset.names or {}
    if names:
        for cls, name in names.items():
            if not class_counts.get(cls):
                issues.append(Issue("W207", dataset.source, f"class {cls} ({name}) has no objects in any split"))
        if "train" in dataset.splits and "val" in dataset.splits:
            for cls, per_split in sorted(class_counts.items()):
                if per_split["train"] and not per_split["val"] and cls in names:
                    issues.append(Issue("W209", dataset.source,
                                        f"class {cls} ({names[cls]}) is in train but has no val objects, "
                                        "so its mAP can't be measured"))

    skipped = report.skipped_images
    for split, images in dataset.splits.items():
        split_stats[split]["skipped"] = sum(1 for i in set(images) if i in skipped)
    report.stats = {
        "splits": {s: dict(c) for s, c in split_stats.items()},
        "classes": {
            (names.get(cls, str(cls))): dict(per_split) for cls, per_split in sorted(class_counts.items())
        },
        "sizes": dict(sizes),
    }
    issues.sort(key=lambda i: (i.code[0] != "E", i.code[0] != "W", i.path, i.line or 0, i.code))
    return report
