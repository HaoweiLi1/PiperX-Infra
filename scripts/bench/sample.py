"""Select the training sample starts of a training set (bench/sampling.py).

    python -m scripts.bench.sample datasets/refined/<name>/train

Input: a LeRobot training split. Output: `<split>_starts.npz` next to it (or `--output`), for
`scripts.bench.finetune --sample-indices`, and the motion and selection counts on standard output. Frames in
motion and the time before a motion are all kept; the remaining stationary frames are thinned with the
thresholds of `data.sampling` in config/bench.yaml.
"""

import argparse
import json
from pathlib import Path

from bench.sampling import build
from src.utils.config import load


def main() -> None:
    """Write one index file and print its counts."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="LeRobot training split")
    parser.add_argument("--output", type=Path, help="index file (default: <dataset>_starts.npz beside it)")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    output = args.output or dataset.parent / f"{dataset.name}_starts.npz"
    print(json.dumps(build(dataset, output, load("bench")["data"]["sampling"]), indent=2))
    print(output)


if __name__ == "__main__":
    main()
