"""Score CGTipNet and fixed external baselines, then export selected overlays.

Requires a tipnova checkout with visualize_count_ablation.py.
Use the same command with --scores-only and then --render-only to reuse scores.
"""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tipnova", type=Path, required=True, help="Path to updated tipnova checkout")
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--tipnova", type=Path)
    known, _ = bootstrap.parse_known_args()
    if known.tipnova is None:
        if any(flag in sys.argv[1:] for flag in ("-h", "--help")):
            print(__doc__)
            print("Pass --tipnova /path/to/tipnova --help to see all options.")
            return
        parser.error("--tipnova is required")
    repo = known.tipnova.resolve()
    sys.path.insert(0, str(repo))
    from visualize_count_ablation import add_options, tip_command, workflow

    add_options(parser)
    parser.add_argument("--cgtipnet-weights", type=Path, required=True)
    parser.add_argument("--baseline", action="append", required=True, metavar="MODEL=WEIGHTS",
                        help="Repeat for pet, p2rloss, apgcc, sah, p2pnet or cltr")
    parser.add_argument("--cltr-queries", type=int, default=500)
    parser.add_argument("--bench-root", type=Path)
    parser.add_argument("--trust-checkpoint", action="store_true")
    args = parser.parse_args()
    commands = {
        "cgtipnet": [tip_command(repo, args.cgtipnet_weights, args), "--input", ["--paper"]],
    }
    predict = Path(__file__).resolve().with_name("predict.py")
    supported = {"pet", "p2rloss", "apgcc", "sah", "p2pnet", "cltr"}
    for value in args.baseline:
        name, sep, weights = value.partition("=")
        if not sep or not weights or name not in supported or name in commands:
            parser.error("Use a unique supported MODEL=WEIGHTS for each baseline")
        base = [sys.executable, str(predict), "--model", name, "--weights",
                str(Path(weights).resolve()), "--device", args.device, "--mode", "full"]
        if args.trust_checkpoint:
            base.append("--trust-checkpoint")
        if args.bench_root and name in {"p2pnet", "cltr"}:
            base.extend(["--bench-root", str(args.bench_root.resolve())])
        if name == "cltr":
            base.extend(["--cltr-queries", str(args.cltr_queries)])
        commands[name] = [base, "--input", ["--no-save-points", "--no-save-annotations"]]
    workflow(args, commands)


if __name__ == "__main__":
    main()
