"""Find a YOLO dataset's splits, images, label files and class names.

The input is either an Ultralytics ``data.yaml`` or a folder. Each split
(``train``, ``val``, ``test``) can be a folder of images, a ``.txt`` file that
lists images, or a list of those, as in Ultralytics. Labels are found with the
same rule Ultralytics uses: the last ``/images/`` in an image path becomes
``/labels/`` and the extension becomes ``.txt``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml

IMAGE_EXTENSIONS = (".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp", ".pfm", ".heic")
SPLITS = ("train", "val", "test")


class DatasetError(ValueError):
    """The dataset description can't be used."""


@dataclass
class Dataset:
    root: str
    splits: dict[str, list[str]]
    names: dict[int, str] | None
    source: str
    notes: list[str] = field(default_factory=list)
    kpt_shape: tuple[int, int] | None = None

    @property
    def class_count(self) -> int | None:
        return None if self.names is None else len(self.names)


def label_path(image: str) -> str:
    """Ultralytics' rule: .../images/.../x.jpg -> .../labels/.../x.txt

    The path is normalised first, so "images/train" written in a YAML on
    Windows (giving ds\\images/train\\x.jpg) still matches.
    """
    image = os.path.normpath(image)
    marker = f"{os.sep}images{os.sep}"
    if marker in image:
        head, tail = image.rsplit(marker, 1)
        image = f"{head}{os.sep}labels{os.sep}{tail}"
    return os.path.splitext(image)[0] + ".txt"


def _images_in(folder: str) -> list[str]:
    found = []
    for directory, subdirs, files in os.walk(folder):
        subdirs.sort()
        for name in sorted(files):
            if name.lower().endswith(IMAGE_EXTENSIONS):
                found.append(os.path.join(directory, name))
    return found


def _images_from_list(path: str) -> list[str]:
    parent = os.path.dirname(os.path.abspath(path))
    images = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            entry = line.strip()
            if not entry:
                continue
            if entry.startswith("./"):
                entry = os.path.join(parent, entry[2:])
            elif not os.path.isabs(entry):
                entry = os.path.join(parent, entry)
            images.append(os.path.normpath(entry))
    return images


def _split_images(spec, root: str, split: str) -> list[str]:
    entries = spec if isinstance(spec, list) else [spec]
    images: list[str] = []
    for entry in entries:
        path = os.path.normpath(entry if os.path.isabs(str(entry)) else os.path.join(root, str(entry)))
        if os.path.isdir(path):
            images += _images_in(path)
        elif os.path.isfile(path) and path.lower().endswith(".txt"):
            images += _images_from_list(path)
        else:
            raise DatasetError(f"{split}: {path} is neither a folder nor a .txt list of images")
    return images


def _names(data: dict) -> dict[int, str] | None:
    names = data.get("names")
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    if isinstance(names, dict):
        try:
            mapped = {int(k): str(v) for k, v in names.items()}
        except (TypeError, ValueError):
            raise DatasetError("names: keys must be class numbers") from None
        if sorted(mapped) != list(range(len(mapped))):
            raise DatasetError("names: class numbers must run 0, 1, 2, ... without gaps")
        return mapped
    if names is not None:
        raise DatasetError("names must be a list or a {number: name} mapping")
    if data.get("nc") is not None:
        return {i: str(i) for i in range(int(data["nc"]))}
    return None


def from_yaml(path: str) -> Dataset:
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise DatasetError(f"{path} is not valid YAML ({e})") from None
    if not isinstance(data, dict):
        raise DatasetError(f"{path} is not a YAML mapping")

    notes = []
    here = os.path.dirname(os.path.abspath(path))
    root = data.get("path")
    if root is None:
        root = here
    elif not os.path.isabs(str(root)):
        candidates = [os.path.normpath(os.path.join(here, str(root))), os.path.abspath(str(root))]
        root = next((c for c in candidates if os.path.isdir(c)), None)
        if root is None:
            raise DatasetError(
                f"path: {data['path']!r} was found neither next to {os.path.basename(path)} "
                "nor in the current folder. Ultralytics would look in its datasets_dir setting; "
                "use an absolute path to be sure."
            )
        if root != candidates[0]:
            notes.append(f"path {data['path']!r} was resolved from the current folder, not the YAML's folder")
    if not os.path.isdir(root):
        raise DatasetError(f"path: {root} is not a folder")

    splits = {}
    for split in SPLITS:
        if data.get(split):
            splits[split] = _split_images(data[split], root, split)
    if not splits:
        raise DatasetError(f"{path} names no train, val or test split")
    kpt_shape = data.get("kpt_shape")
    if kpt_shape is not None:
        if not (isinstance(kpt_shape, list) and len(kpt_shape) == 2 and kpt_shape[1] in (2, 3)):
            raise DatasetError("kpt_shape must be [number of keypoints, 2 or 3]")
        kpt_shape = (int(kpt_shape[0]), int(kpt_shape[1]))
    return Dataset(root, splits, _names(data), path, notes, kpt_shape)


def from_folder(path: str) -> Dataset:
    images_dir = os.path.join(path, "images")
    if os.path.isdir(images_dir):
        splits = {s: _images_in(os.path.join(images_dir, s))
                  for s in sorted(os.listdir(images_dir)) if os.path.isdir(os.path.join(images_dir, s))}
        splits = {s: imgs for s, imgs in splits.items() if imgs}
        loose = [p for p in _images_in(images_dir) if os.path.dirname(p) == images_dir]
        if loose:
            splits = {"all": _images_in(images_dir)} if not splits else {**splits, "(images root)": loose}
        if not splits:
            raise DatasetError(f"{images_dir} has no images")
        return Dataset(path, splits, None, path)
    images = _images_in(path)
    if images:
        return Dataset(path, {"all": images}, None, path)
    raise DatasetError(f"{path} has no images and no images/ folder; pass a data.yaml or the dataset folder")


def load_dataset(path: str, names_file: str | None = None) -> Dataset:
    if not os.path.exists(path):
        raise DatasetError(f"no such file or folder: {path}")
    if os.path.isdir(path):
        yaml_files = [n for n in ("data.yaml", "data.yml", "dataset.yaml") if os.path.isfile(os.path.join(path, n))]
        dataset = from_yaml(os.path.join(path, yaml_files[0])) if yaml_files else from_folder(path)
    else:
        dataset = from_yaml(path)
    if names_file:
        with open(names_file, encoding="utf-8") as f:
            dataset.names = {i: line.strip() for i, line in enumerate(l for l in f if l.strip())}
    return dataset
