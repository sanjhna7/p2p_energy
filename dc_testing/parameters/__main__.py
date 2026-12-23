"""Run from the repository root using python -m dc_testing.parameters OUTPUT_DIR."""
import argparse
from pathlib import Path

from . import audit, robustness, stress, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for CSV results")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    args.output.mkdir(parents=True)
    for stage in (audit, robustness, stress, verify):
        stage.run(args.output)
    print(f"Parameter checks passed. Results in {args.output}")


if __name__ == "__main__":
    main()
