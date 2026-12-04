import pytest
from helpers import write_text

from boxlint.labels import check_file, iou, parse_line


def codes(path, text, **kwargs):
    label = write_text(path, text)
    rows, issues = check_file(label, kwargs.pop("classes", 2), kwargs.pop("size", (100, 50)), **kwargs)
    return [(i.code, i.line) for i in issues], rows, issues


def test_clean_file_has_no_issues(tmp_path):
    found, rows, _ = codes(tmp_path / "a.txt", "0 0.5 0.5 0.2 0.4\n1 0.25 0.25 0.1 0.1\n\n")
    assert found == []
    assert [r.kind for r in rows] == ["box", "box"]


@pytest.mark.parametrize("line, code, skips", [
    ("0 0.5 0.5 0.2", "E101", True),           # too few values
    ("0 0.5 0.5 0.2 0.2 0.1", "E101", True),   # six values: neither box nor polygon
    ("0 0.5 abc 0.2 0.2", "E101", True),
    ("0 0.5 nan 0.2 0.2", "E101", True),
    ("2 0.5 0.5 0.2 0.2", "E102", True),       # only classes 0 and 1 exist
    ("-1 0.5 0.5 0.2 0.2", "E102", True),
    ("0.5 0.5 0.5 0.2 0.2", "E102", False),
    ("0 0.5 0.5 0 0.2", "E103", False),
    ("0 320 240 64 48", "E104", True),          # pixels instead of fractions
    ("0 0.1 0.1 0.2 0.2 0.3", "E101", True),
    ("0 0.1 0.1 0.2 0.2 0.3 0.3 0.4", "E105", True),  # 7 coordinates: not pairs
])
def test_bad_lines(line, code, skips):
    row, issues = parse_line(1, line, "x.txt", 2, None)
    assert issues[0].code == code
    assert issues[0].skips_image is skips
    assert row.drop


def test_rounding_outside_range_is_reported_but_kept_for_clamping():
    row, issues = parse_line(1, "0 0.5 0.5 1.0000004 0.2", "x.txt", 2, None)
    assert [i.code for i in issues] == ["E104"] and issues[0].skips_image
    assert not row.drop


def test_box_past_edge_is_a_warning(tmp_path):
    found, _, _ = codes(tmp_path / "a.txt", "0 0.95 0.5 0.2 0.2\n")
    assert found == [("W208", 1)]


def test_duplicates_and_tiny_boxes(tmp_path):
    text = "0 0.5 0.5 0.2 0.4\n0 0.5 0.5 0.2 0.4\n0 0.501 0.5 0.2 0.4\n1 0.5 0.5 0.2 0.4\n0 0.1 0.1 0.01 0.01\n"
    found, rows, issues = codes(tmp_path / "a.txt", text)
    assert ("W201", 2) in found and ("W201", 3) in found
    assert ("W201", 4) not in found  # other class
    assert ("W202", 5) in found  # 1 x 0.5 px on a 100 x 50 image
    assert "the same as line 1" in issues[[i.line for i in issues].index(2)].message
    assert [r.drop for r in rows] == [False, True, True, False, False]


def test_polygons_and_mixing(tmp_path):
    found, rows, _ = codes(tmp_path / "a.txt", "0 0.1 0.1 0.5 0.1 0.3 0.4\n")
    assert found == [] and rows[0].kind == "polygon"
    assert rows[0].bbox() == (0.1, 0.1, 0.5, 0.4)
    found, _, issues = codes(tmp_path / "b.txt", "0 0.1 0.1 0.5 0.1 0.3 0.4\n1 0.5 0.5 0.2 0.2\n")
    assert [c for c, _ in found] == ["W206"]
    assert "2-point" in issues[0].message


def test_pose_lines_use_kpt_shape(tmp_path):
    ok = "0 0.5 0.5 0.2 0.2 0.5 0.5 2 0.6 0.6 1\n"
    found, rows, _ = codes(tmp_path / "a.txt", ok, kpt_shape=(2, 3))
    assert found == [] and rows[0].kind == "pose"
    found, _, _ = codes(tmp_path / "b.txt", "0 0.5 0.5 0.2 0.2 1.5 0.5 2 0.6 0.6 1\n", kpt_shape=(2, 3))
    assert found == [("E104", 1)]
    found, _, _ = codes(tmp_path / "c.txt", "0 0.5 0.5 0.2 0.2 0.5 0.5\n", kpt_shape=(2, 3))
    assert found == [("E101", 1)]


def test_not_utf8(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"0 0.5 0.5 0.2 0.2\xff\xfe\n")
    _, issues = check_file(str(path), 2, None)
    assert issues[0].code == "E101" and issues[0].message == "not UTF-8 text"


def test_iou():
    assert iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1
    assert iou((0, 0, 1, 1), (0.5, 0, 1.5, 1)) == pytest.approx(1 / 3)
    assert iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0
