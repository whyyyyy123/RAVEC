"""Command-line collection, learning and label-free evaluation."""

import argparse
import json
from pathlib import Path

from .collection import collect
from .evaluation import evaluate
from .records import attach


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("collect", "evaluate"):
        p = commands.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--tasks", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--controller")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--price", type=float, default=0.01)
    commands.choices["collect"].add_argument("--parents-per-domain", type=int, default=4000)
    p = commands.choices["evaluate"]
    p.add_argument(
        "--methods",
        nargs="+",
        choices=["single", "bon", "root", "greedy", "ravec"],
        default=["single", "bon", "ravec"],
    )
    p.add_argument("--replicates", type=int, default=64)
    p.add_argument("--fit", type=int, default=0)
    p.add_argument("--policy", help="Frozen validation-selected price mixture JSON")
    p = commands.add_parser("attach-labels")
    for key in ("bank", "labels", "output"):
        p.add_argument("--" + key, required=True)
    p = commands.add_parser("train")
    for key in ("train", "calibration", "validation", "config", "output"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "train":
        from .train import fit, load_bank

        fit(
            load_bank(args.train),
            load_bank(args.calibration),
            load_bank(args.validation),
            json.loads(Path(args.config).read_text()),
            args.output,
            args.seed,
        )
    else:
        {"collect": collect, "evaluate": evaluate, "attach-labels": attach}[args.command](args)


if __name__ == "__main__":
    main()
