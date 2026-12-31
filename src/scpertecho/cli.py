"""Predict expression changes, match profiles and select perturbation targets."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .matching import match_files
from .predict import contexts, load_model, predict, predict_context, verify
from .selection import select_panel


def main(argv=None):
    parser = argparse.ArgumentParser(prog="scpertecho", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="List prepared inputs and their dimensions")
    commands.add_parser("verify", help="Verify files and numerical reference values")
    run = commands.add_parser("predict", help="Write gene expression changes to a new .npz file")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--context", choices=contexts())
    source.add_argument("--panel", type=Path, help="Custom prepared input archive")
    run.add_argument("--features", type=Path, help="Gene dictionary for a custom panel")
    run.add_argument("--output", required=True, type=Path)
    choose = commands.add_parser("select", help="Select targets from a prediction file")
    choose.add_argument("predictions", type=Path)
    choose.add_argument("--budget", type=int, default=8)
    match = commands.add_parser("match", help="Match two observed profiles to two predictions")
    for field, description in (
        ("forecasts", "Two predicted profiles"), ("observed", "Two measured profiles"),
        ("panel", "Readout gene list"), ("exclude", "Perturbed gene list"),
    ):
        match.add_argument("--" + field, type=Path, required=True, help=description + " (.csv)")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        if args.action in {"list", "verify"}:
            dimensions = verify() if args.action == "verify" else contexts()
            print("context\ttargets\tgenes")
            for name, (n, m) in dimensions.items():
                print(name, n, m, sep="\t")
            if args.action == "verify":
                print("Verified all files and response checks.")
        elif args.action == "predict":
            if args.features and not args.panel:
                parser.error("Use --features only with --panel")
            if args.output.suffix != ".npz" or args.output.exists():
                parser.error("Choose a new .npz output path")
            if args.panel:
                result = predict(load_model(), args.panel, args.features)
            else:
                result = predict_context(args.context)
            with args.output.open("xb") as stream:
                np.savez_compressed(stream, **result)
            print("Wrote", result["response"].shape, "predicted changes to", args.output)
        elif args.action == "select":
            with np.load(args.predictions, allow_pickle=False) as p:
                rows = select_panel(p["response"], p["target_ids"], args.budget)
                ids, names = p["target_ids"], p["target_names"]
                print("rank\ttarget_id\tsymbol")
                for rank, index in enumerate(rows, start=1):
                    print(rank, ids[index], names[index], sep="\t")
        else:
            result = match_files(args.forecasts, args.observed, args.panel, args.exclude)
            print(json.dumps(result, indent=2))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
