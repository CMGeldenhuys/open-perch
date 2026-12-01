"""The ``open-perch`` command line.

Subcommands:

* ``open-perch convert``: convert an official Perch SavedModel (v1, v2 or
  SurfPerch) into a ``.pt`` file for :func:`open_perch.load_perch`.  Needs the
  ``[conversion]`` extra (TensorFlow).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from open_perch import __version__


def main(argv: list[str] | None = None) -> int:
    """Run the ``open-perch`` command line.

    Args:
      argv: arguments without the program name; defaults to ``sys.argv[1:]``.

    Returns:
      The process exit code: 0 on success, 2 if the subcommand failed.  With
      ``OPEN_PERCH_DEBUG=1`` in the environment a failure is re-raised, with
      its full traceback, instead.
    """
    parser = argparse.ArgumentParser(
        prog="open-perch",
        description="Tools for open-perch, the PyTorch port of Perch v1 / v2 / SurfPerch.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"open-perch {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    from open_perch import convert

    convert_parser = sub.add_parser(
        "convert",
        help="Convert an official Perch SavedModel to PyTorch weights (needs [conversion]).",
        description=(
            "Convert an official Perch SavedModel to a .pt file for "
            "open_perch.load_perch(..., weights_path=...).  Needs the [conversion] extra: "
            "pip install 'open-perch[conversion]'."
        ),
    )
    convert.add_arguments(convert_parser)
    convert_parser.set_defaults(run=convert.run)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        return args.run(args)
    except (ImportError, ValueError, RuntimeError) as e:
        if os.environ.get("OPEN_PERCH_DEBUG") == "1":
            raise
        print(f"open-perch {args.command}: error: {e}", file=sys.stderr)
        if e.__cause__ is not None:
            cause = e.__cause__
            print(f"  caused by: {type(cause).__name__}: {cause}", file=sys.stderr)
        print("  (set OPEN_PERCH_DEBUG=1 for the full traceback)", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
