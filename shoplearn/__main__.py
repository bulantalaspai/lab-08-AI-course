"""Command line entry point, run as ``python -m shoplearn``."""

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    """The command line parser of ``python -m shoplearn``."""
    return argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Train, resume, evaluate and compare a Q-learning shop manager.")


def main(argv: list[str] | None = None) -> int:
    """Run the program and return its exit code."""
    build_parser().parse_args(argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
