"""CLI for preparing or checking source-separated distance data."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

from .bundle import catalog, prepare, verify


def main():
    p = argparse.ArgumentParser(prog="python -m uavrange")
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("prepare", help="Create a new, checked local bundle")
    a.add_argument("--source", choices=("both", "antiuav3d", "ruseno"), default="both")
    a.add_argument("--out", required=True, type=Path, help="New output directory")
    a.add_argument("--cache", type=Path, default=Path(".cache"), help="Reusable download directory")
    a.add_argument("--anti-local", type=Path, help="Extracted AntiUAV3D root or original ZIP")
    a.add_argument("--ruseno-zip", type=Path, help="Original DataverseNO V1 ZIP")
    a.add_argument(
        "--band",
        choices=("all", "long"),
        default="all",
        help="AntiUAV3D only. long selects slant ranges from 200 to below 300 m",
    )
    a.add_argument(
        "--per-cell",
        type=int,
        default=3,
        help="AntiUAV3D maximum per sequence and 100 m band. 0 keeps all selected records",
    )
    a.add_argument(
        "--val-group",
        default=[],
        action="append",
        help="Hold out this sequence or site for development. Repeatable.",
    )
    a.set_defaults(action="prepare")
    c = sub.add_parser("catalog", help="Get AntiUAV3D train labels and calibration without images")
    c.add_argument("--out", type=Path, required=True, help="New CSV path")
    c.add_argument("--cache", type=Path, default=Path(".cache"))
    c.add_argument("--anti-local", type=Path, help="Extracted root or original ZIP")
    c.add_argument("--band", choices=("all", "long"), default="all")
    c.set_defaults(action="catalog")
    v = sub.add_parser(
        "verify", help="Check saved images, annotations, groups and checksums offline"
    )
    v.add_argument("bundle", type=Path)
    v.set_defaults(action="verify")
    args = p.parse_args()
    try:
        if args.action == "prepare":
            if args.per_cell < 0:
                p.error("--per-cell cannot be negative")
            if args.source == "ruseno" and (
                args.anti_local or args.band != "all" or args.per_cell != 3
            ):
                p.error("AntiUAV3D options require an AntiUAV3D source")
            if args.source == "antiuav3d" and args.ruseno_zip:
                p.error("--ruseno-zip requires a Ruseno source")
            prepare(args)
        elif args.action == "catalog":
            catalog(args)
        else:
            verify(args.bundle)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        p.exit(1, f"Failed: {exc}\n")


if __name__ == "__main__":
    main()
