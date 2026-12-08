"""Command line entry point, run as ``python -m shoplearn``."""

import argparse
import json
import sys
from collections.abc import Callable

from shoplearn import checkpoint, evaluation
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, Run, new_run,
                                train)


class CommandError(Exception):
    """The command cannot be carried out as given (for example a resume that does not match)."""


def _number(convert: Callable[[str], float], allowed: Callable[[float], bool], rule: str):
    """An argparse type: ``convert`` the text, then reject it unless ``allowed`` holds."""
    def parse(text: str):
        try:
            value = convert(text)
        except ValueError:
            value = None
        if value is None or not allowed(value):
            raise argparse.ArgumentTypeError(f"{text!r} is not allowed, must be {rule}")
        return value
    return parse


NON_NEGATIVE_INT = _number(int, lambda v: v >= 0, "an integer >= 0")
POSITIVE_INT = _number(int, lambda v: v >= 1, "an integer >= 1")
AT_LEAST_TWO = _number(int, lambda v: v >= 2, "an integer >= 2")
ALPHA = _number(float, lambda v: 0 < v <= 1, "in (0, 1]")
HALF_LIFE = _number(float, lambda v: v > 0, "> 0 (inf allowed)")
EPSILON = _number(float, lambda v: 0 <= v <= 1, "in [0, 1]")


def build_parser() -> argparse.ArgumentParser:
    """The command line parser of ``python -m shoplearn``."""
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Train, resume, evaluate and compare a Q-learning shop manager.")
    commands = parser.add_subparsers(dest="command", required=True)

    cmd = commands.add_parser("train", help="train for some days, optionally resuming")
    cmd.add_argument("--fee", type=NON_NEGATIVE_INT, required=True, help="delivery fee")
    cmd.add_argument("--days", type=POSITIVE_INT, required=True, help="days to train in this run")
    cmd.add_argument("--seed", type=NON_NEGATIVE_INT, required=True, help="seed of the run")
    cmd.add_argument("--out", required=True, help="checkpoint file to write")
    cmd.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    cmd.add_argument("--alpha", type=ALPHA, help=f"first step size (default {DEFAULT_ALPHA})")
    cmd.add_argument("--half-life", type=HALF_LIFE,
                     help=f"step-size half-life in visits (default {DEFAULT_HALF_LIFE:g})")
    cmd.add_argument("--epsilon", type=EPSILON, help=f"exploration (default {DEFAULT_EPSILON})")
    cmd.set_defaults(handler=cmd_train)

    cmd = commands.add_parser("evaluate", help="score the greedy policy of a checkpoint")
    cmd.add_argument("file", metavar="FILE", help="checkpoint to evaluate")
    cmd.set_defaults(handler=cmd_evaluate)

    cmd = commands.add_parser("compare", help="compare the three routes of Lab 07")
    cmd.add_argument("--fee", type=NON_NEGATIVE_INT, required=True, help="delivery fee")
    cmd.add_argument("--days", type=POSITIVE_INT, required=True, help="days for Q-learning")
    cmd.add_argument("--n-seeds", type=AT_LEAST_TWO, required=True, help="seeds 0 .. K-1")
    cmd.set_defaults(handler=cmd_compare)
    return parser


def resumed_run(args: argparse.Namespace) -> Run:
    """Load ``--resume`` and check that every setting given on the command line matches it."""
    run = checkpoint.load(args.resume)
    for option, given, saved in (("--fee", args.fee, run.fee), ("--seed", args.seed, run.seed),
                                 ("--alpha", args.alpha, run.alpha),
                                 ("--half-life", args.half_life, run.half_life),
                                 ("--epsilon", args.epsilon, run.epsilon)):
        if given is not None and given != saved:
            raise CommandError(f"{option} {given} does not match the checkpoint {args.resume} "
                               f"({option} {saved})")
    return run


def cmd_train(args: argparse.Namespace) -> None:
    """``train``: start or resume a run, train ``--days`` more days, save it to ``--out``."""
    if args.resume:
        run = resumed_run(args)
    else:
        run = new_run(args.fee, args.seed,
                      DEFAULT_ALPHA if args.alpha is None else args.alpha,
                      DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
                      DEFAULT_EPSILON if args.epsilon is None else args.epsilon)
    train(run, args.days)
    checkpoint.save(run, args.out)
    print(f"trained {args.days} days ({run.days_trained} in total), saved to {args.out}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    """``evaluate``: print one JSON object describing the checkpoint's greedy policy."""
    print(json.dumps(evaluation.evaluate(checkpoint.load(args.file))))


def cmd_compare(args: argparse.Namespace) -> None:
    """``compare``: print one JSON object with the optimum and one entry per route."""
    print(json.dumps(evaluation.compare(args.fee, args.days, args.n_seeds)))


def main(argv: list[str] | None = None) -> int:
    """Run the program and return its exit code."""
    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except (CheckpointError, CommandError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
