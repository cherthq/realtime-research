"""Change first-packet admission alone, on the frozen combined renderer."""

import argparse
import sys
from pathlib import Path

from phase3.pace import MODES, main

from .onset import install

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--shadow", action="store_true")
    args, options = parser.parse_known_args()
    sys.argv[1:] = options
    names = ("joint7", "choose40") if args.shadow else ("joint7", "paced7", "pacedb7")
    main(
        modes=dict.fromkeys(names, MODES["joint7"]),
        tune=install,
        extra_sources=(Path(__file__), Path(__file__).with_name("onset.py")),
    )
