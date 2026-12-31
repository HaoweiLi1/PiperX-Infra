"""Check a closed station recording. Print per-episode frame and tick counts, rates (Hz) and peak offsets (ms)."""

import argparse
import json
from pathlib import Path

from data_collection.verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Station dataset directory under datasets/original")
    reports = verify(parser.parse_args().root)
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
