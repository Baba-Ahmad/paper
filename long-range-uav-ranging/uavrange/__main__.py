"""CLI for preparing or checking source-separated distance data."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

from .bundle import catalog, prepare, verify


def main():
    p = argparse.ArgumentParser(prog="python -m uavrange")
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("prepare", help="Create a new, checked local bundle")
    a.add_argument("--source", choices=("antiuav3d",), default="antiuav3d")
    a.add_argument("--out", required=True, type=Path, help="New output directory")
    a.add_argument("--cache", type=Path, default=Path(".cache"), help="Reusable download directory")
    a.add_argument("--anti-local", type=Path, help="Extracted AntiUAV3D root or original ZIP")
    a.add_argument(
        "--band",
        choices=("all", "long"),
        default="long",
        help="AntiUAV3D only. long selects slant ranges from 200 to below 300 m",
    )
    a.add_argument(
        "--per-cell",
        type=int,
        default=20,
        help="AntiUAV3D maximum per sequence and 100 m band. 0 keeps all selected records",
    )
    a.add_argument(
        "--val-group",
        default=[],
        action="append",
        help="Hold out this sequence for development. Repeatable.",
    )
    a.set_defaults(action="prepare")
    m = sub.add_parser("mav6d", help="Build the separate near-range Phantom 4 control")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--local", type=Path, help="MAV6D root containing util.py and phantom4/")
    m.add_argument("--cache", type=Path, default=Path(".cache"))
    m.add_argument(
        "--val-group", action="append", default=[], help="Hold out a group, e.g. 03_0310"
    )
    m.set_defaults(action="mav6d")
    c = sub.add_parser("catalog", help="Get AntiUAV3D train labels and calibration without images")
    c.add_argument("--out", type=Path, required=True, help="New CSV path")
    c.add_argument("--cache", type=Path, default=Path(".cache"))
    c.add_argument("--anti-local", type=Path, help="Extracted root or original ZIP")
    c.add_argument("--band", choices=("all", "long"), default="long")
    c.set_defaults(action="catalog")
    v = sub.add_parser(
        "verify", help="Check saved images, annotations, groups and checksums offline"
    )
    v.add_argument("bundle", type=Path)
    v.set_defaults(action="verify")
    b = sub.add_parser(
        "compare", help="Compare boxes and slant ranges on the same development images"
    )
    b.add_argument("bundle", type=Path)
    b.add_argument("--template", action="store_true", help="Create an empty predictions CSV")
    b.add_argument("--raw", type=Path)
    b.add_argument("--refined", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.set_defaults(action="compare")
    args = p.parse_args()
    try:
        if args.action in ("prepare", "mav6d"):
            if args.action == "prepare" and args.per_cell < 0:
                p.error("--per-cell cannot be negative")
            prepare(args)
        elif args.action == "catalog":
            catalog(args)
        elif args.action == "compare":
            from .compare import run

            run(args)
        else:
            verify(args.bundle)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        p.exit(1, f"Failed: {exc}\n")


if __name__ == "__main__":
    main()
