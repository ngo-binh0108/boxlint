import json
import os

from helpers import make_dataset

from boxlint.checks import run_checks
from boxlint.cli import main
from boxlint.dataset import load_dataset
from boxlint.fix import write_fixed

MESSY = (
    "0 0.5 0.5 0.2 0.2\n"           # fine, copied as is
    "0 0.5 0.5 0.2 0.2\n"           # duplicate, dropped
    "0 0.95 0.5 0.2 0.2\n"          # past the right edge, clamped
    "1 0.5 0.5 1.0000004 0.2\n"     # rounding outside 0..1, clamped
    "5 0.5 0.5 0.2 0.2\n"           # unknown class, dropped
    "0 320 240 64 48\n"             # pixels, dropped
    "0 0.1 0.1 1.2 0.1 0.3 0.4\n"   # polygon point outside, dropped (far outside)
    "1 0.1 0.1 0.5 0.1 0.3 1.0002\n"  # polygon rounding, clamped
)


def test_fix_writes_clean_labels(tmp_path):
    data = make_dataset(tmp_path / "ds", {"train/messy": MESSY, "train/clean": "1 0.5 0.5 0.2 0.2\n"})
    out = tmp_path / "fixed"
    summary = write_fixed(run_checks(load_dataset(data)), str(out))
    assert summary["files"] == 2 and summary["changed_files"] == 1
    assert summary["dropped_lines"] == 4 and summary["clamped_lines"] == 3

    lines = (out / "labels" / "train" / "messy.txt").read_text().splitlines()
    assert lines[0] == "0 0.5 0.5 0.2 0.2"
    assert lines[1] == "0 0.925000 0.500000 0.150000 0.200000"
    assert lines[2] == "1 0.500000 0.500000 1.000000 0.200000"
    assert lines[3] == "1 0.100000 0.100000 0.500000 0.100000 0.300000 1.000000"
    assert len(lines) == 4
    assert (out / "labels" / "train" / "clean.txt").read_text() == "1 0.5 0.5 0.2 0.2\n"

    # the fixed labels pass the checks (apart from nothing)
    for name in ("messy", "clean"):
        target = tmp_path / "ds" / "labels" / "train" / f"{name}.txt"
        target.write_text((out / "labels" / "train" / f"{name}.txt").read_text())
    assert [i.code for i in run_checks(load_dataset(data)).issues if i.severity == "error"] == []


def test_fix_refuses_a_non_empty_folder(tmp_path, capsys):
    data = make_dataset(tmp_path / "ds", {"train/a": "0 0.5 0.5 0.2 0.2\n"})
    out = tmp_path / "fixed"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    assert main(["fix", data, "-o", str(out)]) == 2
    assert "not an empty folder" in capsys.readouterr().err


def test_check_exit_codes_and_text(tmp_path, capsys):
    clean = make_dataset(tmp_path / "clean", {"train/a": "0 0.5 0.5 0.2 0.2\n", "val/b": "0 0.4 0.4 0.2 0.2\n"},
                         names=("cat",))
    assert main(["check", clean]) == 0
    assert "no problems found" in capsys.readouterr().out

    warn = make_dataset(tmp_path / "warn", {"train/a": "0 0.95 0.5 0.2 0.2\n"}, names=("cat",))
    assert main(["check", warn]) == 0
    assert main(["check", warn, "--strict"]) == 1
    capsys.readouterr()

    bad = make_dataset(tmp_path / "bad", {"train/a": MESSY})
    assert main(["check", bad]) == 1
    out = capsys.readouterr().out
    assert "E104 outside 0..1" in out
    assert "labels" in out and "a.txt:6" in out.replace(os.sep, "/")
    assert "1 image(s) would be left out of Ultralytics training" in out


def test_check_json(tmp_path, capsys):
    data = make_dataset(tmp_path / "ds", {"train/a": "0 50 25 20 10\n"})
    assert main(["check", data, "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["issues"][0]["code"] == "E104" and result["issues"][0]["skips_image"]
    assert len(result["skipped_images"]) == 1


def test_limit_shortens_long_lists(tmp_path, capsys):
    data = make_dataset(tmp_path / "ds", {"train/a": "0 0.95 0.5 0.2 0.2\n" * 1 + "".join(
        f"0 0.{i}5 0.95 0.05 0.2\n" for i in range(1, 6))}, names=("cat",))
    main(["check", data, "--limit", "2"])
    assert "... 4 more" in capsys.readouterr().out


def test_errors_are_one_line(tmp_path, capsys):
    assert main(["check", str(tmp_path / "missing.yaml")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("boxlint: error: no such file") and "Traceback" not in err
    bad = tmp_path / "bad.yaml"
    bad.write_text("train: [unclosed\n")
    assert main(["check", str(bad)]) == 2
    assert "not valid YAML" in capsys.readouterr().err
