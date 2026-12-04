import os

import pytest
from helpers import make_dataset, write_png, write_text

from boxlint.checks import run_checks
from boxlint.dataset import DatasetError, label_path, load_dataset


def test_label_path_rule():
    j = os.path.join
    assert label_path(j("d", "images", "train", "a.jpg")) == j("d", "labels", "train", "a.txt")
    # only the last images folder is replaced, as in Ultralytics
    assert label_path(j("x", "images", "set", "images", "a.png")) == j("x", "images", "set", "labels", "a.txt")
    assert label_path(j("x", "pics", "a.png")) == j("x", "pics", "a.txt")
    # mixed separators, as when a YAML says "images/train" on Windows
    assert label_path(j("d", "images") + "/train" + os.sep + "a.png") == j("d", "labels", "train", "a.txt")


def test_yaml_with_folders_and_names(tmp_path):
    data = make_dataset(tmp_path / "ds", {"train/a": "0 0.5 0.5 0.2 0.2\n", "val/b": "1 0.5 0.5 0.2 0.2\n"})
    dataset = load_dataset(data)
    assert set(dataset.splits) == {"train", "val"}
    assert dataset.names == {0: "cat", 1: "dog"}
    assert load_dataset(str(tmp_path / "ds")).names == {0: "cat", 1: "dog"}  # folder with data.yaml


def test_txt_split_lists_resolve_like_ultralytics(tmp_path):
    root = tmp_path / "ds"
    write_png(root / "images" / "a.png")
    write_png(root / "images" / "b.png")
    write_text(root / "train.txt", "./images/a.png\nimages/b.png\n\n")
    write_text(root / "data.yaml", "path: .\ntrain: train.txt\nnames: [cat]\n")
    dataset = load_dataset(str(root / "data.yaml"))
    assert [os.path.basename(p) for p in dataset.splits["train"]] == ["a.png", "b.png"]


def test_relative_path_not_found_explains_datasets_dir(tmp_path):
    data = write_text(tmp_path / "data.yaml", "path: nowhere\ntrain: images\nnames: [a]\n")
    with pytest.raises(DatasetError, match="datasets_dir"):
        load_dataset(data)


def test_names_with_gaps_are_rejected(tmp_path):
    data = make_dataset(tmp_path / "ds", {"train/a": None}, names=())
    with open(data, "a", encoding="utf-8") as f:
        f.write("names: {0: cat, 2: dog}\n")
    with pytest.raises(DatasetError, match="without gaps"):
        load_dataset(data)


def test_folder_without_yaml(tmp_path):
    write_png(tmp_path / "ds" / "images" / "train" / "a.png")
    write_png(tmp_path / "ds" / "images" / "val" / "b.png")
    dataset = load_dataset(str(tmp_path / "ds"))
    assert set(dataset.splits) == {"train", "val"} and dataset.names is None


def test_whole_dataset_checks(tmp_path):
    data = make_dataset(tmp_path / "ds", {
        "train/clean": "0 0.5 0.5 0.2 0.2\n",
        "train/pixels": "0 50 25 20 10\n",
        "train/bg": None,
        "train/copy=7": "0 0.5 0.5 0.2 0.2\n",
        "val/leak=7": "0 0.5 0.5 0.2 0.2\n",
    }, names=("cat", "dog", "bird"))
    write_text(tmp_path / "ds" / "labels" / "train" / "orphan.txt", "0 0.5 0.5 0.1 0.1\n")
    write_text(tmp_path / "ds" / "labels" / "train" / "classes.txt", "cat\ndog\n")
    report = run_checks(load_dataset(data))
    found = {(i.code, os.path.basename(i.path)) for i in report.issues}
    assert ("E104", "pixels.txt") in found
    assert ("W205", "leak.png") in found
    assert ("W203", "orphan.txt") in found
    assert ("W207", "data.yaml") in found  # dog and bird have no objects
    assert not any(name == "classes.txt" for _, name in found)
    assert {os.path.basename(p) for p in report.skipped_images} == {"pixels.png"}
    train = report.stats["splits"]["train"]
    assert train == {"images": 4, "labelled": 3, "background": 1, "objects": 2, "skipped": 1}
    assert report.stats["classes"] == {"cat": {"train": 2, "val": 1}}


def test_class_missing_from_val(tmp_path):
    data = make_dataset(tmp_path / "ds", {"train/a": "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n",
                                         "val/b": "0 0.5 0.5 0.2 0.2\n"})
    report = run_checks(load_dataset(data))
    assert [i.code for i in report.issues] == ["W209"]
    assert "dog" in report.issues[0].message


def test_unreadable_and_missing_images(tmp_path):
    root = tmp_path / "ds"
    write_text(root / "images" / "train" / "broken.png", "not an image")
    write_text(root / "train.txt", "./images/train/broken.png\n./images/train/gone.png\n")
    write_text(root / "data.yaml", "path: .\ntrain: train.txt\nnames: [a]\n")
    report = run_checks(load_dataset(str(root / "data.yaml")))
    assert sorted(i.code for i in report.issues if i.severity == "error") == ["E106", "E107"]


def test_duplicate_images_in_one_split(tmp_path):
    data = make_dataset(tmp_path / "ds", {"train/a=5": None, "train/b=5": None}, names=("x",))
    report = run_checks(load_dataset(data))
    assert "W204" in {i.code for i in report.issues}
    assert "W204" not in {i.code for i in run_checks(load_dataset(data), hash_images=False).issues}


def test_train_and_val_pointing_at_the_same_folder(tmp_path):
    root = tmp_path / "ds"
    write_png(root / "images" / "a.png")
    write_text(root / "labels" / "a.txt", "0 50 25 20 10\n")
    write_text(root / "data.yaml", "path: .\ntrain: images\nval: images\nnames: [cat]\n")
    report = run_checks(load_dataset(str(root / "data.yaml")))
    leaks = [i for i in report.issues if i.code == "W205"]
    assert len(leaks) == 1 and "1 of 1 val images are the same files as in train" in leaks[0].message
    assert [i.code for i in report.issues].count("E104") == 1  # reported once, not per split
    assert report.stats["splits"]["val"]["skipped"] == 1
