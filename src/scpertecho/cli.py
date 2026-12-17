"""Compare response profiles and reproduce scPertEcho scores."""

import argparse
import json
from pathlib import Path

from . import __version__
from .matching import match_files
from .reproduce import reproduce


def main(argv=None):
    parser = argparse.ArgumentParser(prog="scpertecho", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    match = sub.add_parser("match", help="Assign two observed responses to two predicted profiles")
    for key, help_text in [
        ("forecasts", "Two predicted response profiles, CSV"),
        ("observed", "Two anonymous response profiles, CSV"),
        ("panel", "Prespecified panel of common genes, CSV"),
        ("exclude", "Genes directly targeted by the screen, CSV"),
    ]:
        match.add_argument("--" + key, required=True, type=Path, help=help_text)
    replay = sub.add_parser("reproduce", help="Run benchmark analyses on the included statistics")
    replay.add_argument("--analysis", choices=("score", "labels", "selective", "diagnostics", "all"), default="all")
    replay.add_argument("--output", required=True, type=Path, help="New directory for output tables")
    args = parser.parse_args(argv)
    try:
        if args.command == "match":
            result = match_files(args.forecasts, args.observed, args.panel, args.exclude)
            print(json.dumps(result, indent=2, allow_nan=False))
        elif args.command == "reproduce":
            tables = reproduce(args.output, args.analysis)
            if args.analysis in ("all", "score"):
                print("All 100 benchmark estimates agree with the reference table.")
            for path in tables:
                print(path)
    except (ValueError, OSError, FloatingPointError, AssertionError) as exc:
        parser.error(str(exc))
    return 0
