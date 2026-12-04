"""Command line: ``boxlint check`` and ``boxlint fix``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

from . import __version__
from .checks import Report, run_checks
from .dataset import DatasetError, load_dataset
from .fix import FixError, write_fixed

CODES = {
    "E101": "bad line", "E102": "bad class", "E103": "zero-size box", "E104": "outside 0..1",
    "E105": "bad polygon", "E106": "unreadable image", "E107": "missing image",
    "W201": "duplicate box", "W202": "tiny box", "W203": "label without image",
    "W204": "duplicate image", "W205": "split leak", "W206": "boxes mixed with polygons",
    "W207": "unused class", "W208": "box past edge", "W209": "class missing from val",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="boxlint", description="Find mistakes in YOLO object-detection datasets.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("data", help="data.yaml, or a dataset folder with images/ and labels/")
        p.add_argument("--names", help="text file with one class name per line (when there is no data.yaml)")
        p.add_argument("--min-box-px", type=float, default=2.0, help="smaller boxes are reported (default 2)")
        p.add_argument("--dup-iou", type=float, default=0.9, help="same-class boxes overlapping this much are "
                       "duplicates (default 0.9)")
        p.add_argument("--no-hash", action="store_true", help="skip duplicate-image and split-leak checks")

    check = commands.add_parser("check", help="report problems (exit 1 if there are errors)")
    common(check)
    check.add_argument("--json", action="store_true", help="print JSON")
    check.add_argument("--limit", type=int, default=20, help="problems shown per code (default 20, 0 = all)")
    check.add_argument("--strict", action="store_true", help="exit 1 on warnings too")

    fix = commands.add_parser("fix", help="write corrected label files to a new folder")
    common(fix)
    fix.add_argument("-o", "--output", required=True, help="new, empty folder for the corrected labels")
    return parser


def _where(issue, root: str) -> str:
    try:
        path = os.path.relpath(issue.path, root)
    except ValueError:
        path = issue.path
    if path.startswith(".."):
        path = issue.path
    return f"{path}:{issue.line}" if issue.line else path


def render(report: Report, limit: int) -> str:
    dataset = report.dataset
    lines = [f"dataset  {dataset.source}"]
    for note in dataset.notes:
        lines.append(f"note     {note}")
    names = dataset.names
    lines.append(f"classes  {len(names)}" if names else "classes  not given (pass --names or a data.yaml)")
    for split, s in report.stats["splits"].items():
        text = (f"{s.get('images', 0)} images, {s.get('labelled', 0)} labelled, "
                f"{s.get('background', 0)} background, {s.get('objects', 0)} objects")
        if s.get("skipped"):
            text += f", {s['skipped']} skipped by Ultralytics"
        lines.append(f"{split:<9}{text}")
    sizes = report.stats["sizes"]
    if sizes:
        total = sum(sizes.values())
        lines.append("sizes    " + ", ".join(f"{k} {sizes.get(k, 0) / total:.0%}" for k in ("small", "medium", "large")))

    by_code: dict[str, list] = {}
    for issue in report.issues:
        by_code.setdefault(issue.code, []).append(issue)
    if not by_code:
        lines.append("")
        lines.append("no problems found")
        return "\n".join(lines)

    for code, items in by_code.items():
        lines.append("")
        lines.append(f"{code} {CODES.get(code, '')} ({len(items)})")
        shown = items if limit == 0 else items[:limit]
        for issue in shown:
            lines.append(f"  {_where(issue, dataset.root)}: {issue.message}")
        if len(items) > len(shown):
            lines.append(f"  ... {len(items) - len(shown)} more (use --limit 0 to see all)")

    counts = Counter(i.severity for i in report.issues)
    lines.append("")
    summary = f"{counts['error']} error(s), {counts['warning']} warning(s)"
    skipped = len(report.skipped_images)
    if skipped:
        summary += f"; {skipped} image(s) would be left out of Ultralytics training"
    lines.append(summary)
    return "\n".join(lines)


def to_json(report: Report) -> dict:
    return {
        "dataset": report.dataset.source,
        "root": report.dataset.root,
        "classes": report.dataset.names,
        "notes": report.dataset.notes,
        "stats": report.stats,
        "skipped_images": sorted(report.skipped_images),
        "issues": [
            {"code": i.code, "severity": i.severity, "path": i.path, "line": i.line,
             "message": i.message, "skips_image": i.skips_image}
            for i in report.issues
        ],
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        if not 0 < args.dup_iou <= 1:
            raise DatasetError("--dup-iou must be above 0 and at most 1")
        dataset = load_dataset(args.data, args.names)
        report = run_checks(dataset, args.min_box_px, args.dup_iou, hash_images=not args.no_hash)

        if args.command == "fix":
            summary = write_fixed(report, args.output)
            print(f"wrote    {summary['files']} label files to {args.output}")
            print(f"changed  {summary['changed_files']} files: {summary['dropped_lines']} lines dropped, "
                  f"{summary['clamped_lines']} clamped")
            if summary["outside_root"]:
                print(f"skipped  {len(summary['outside_root'])} label files outside the dataset root")
            print("images are not copied; review the output, then copy it over the original labels")
            return 0

        if args.json:
            print(json.dumps(to_json(report), indent=2))
        else:
            print(render(report, args.limit))
        if report.errors or (args.strict and report.issues):
            return 1
        return 0
    except (DatasetError, FixError) as e:
        print(f"boxlint: error: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"boxlint: error: {e.filename or ''}: {e.strerror}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
