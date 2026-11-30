import argparse
import sys
from pathlib import Path

from .generator import MODELING_ROOT, generate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Defaults to all modular files in transformer_variants")
    parser.add_argument("--check", action="store_true", help="Exit 1 on stale output")
    args = parser.parse_args(argv)
    sources = args.files or sorted(MODELING_ROOT.glob("transformer_variants/*/modular_*.py"))
    if not sources:
        parser.error("No modular files found")
    clean = True
    try:
        for source in sources:
            clean = generate(source, check=args.check) and clean
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
