r"""Export a recorded dataset to a training set for the bench (data_collection/export.py).

    python -m scripts.data_collection.export datasets/original/real datasets/refined/<name> \
        --action-source servo_command --test-episodes 3 7

Input: a recorded LeRobot dataset, what its `action` holds and the recorded episodes to hold out. Output: the new
folder `output` with `train/`, `test/` (when episodes are held out) and `manifest.json`, at `export_fps` of
config/recording.yaml.
"""

import argparse
import json
from pathlib import Path

import cv2  # noqa: F401  Loads Conda's JPEG library before LeRobot imports Pillow (install/README.md).

from data_collection.export import export
from src.utils.config import load
from src.utils.dataset import ACTION_SOURCES
from src.utils.paths import REFINED_DIR


def main() -> None:
    """Export one training set and print its manifest."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="recorded LeRobot dataset, e.g. datasets/original/real")
    parser.add_argument("output", type=Path, help="new folder of the training set, e.g. datasets/refined/<name>")
    parser.add_argument("--episodes", type=int, nargs="+", help="recorded episodes to export (default: all)")
    parser.add_argument("--test-episodes", type=int, nargs="+", default=[],
                        help="exported episodes held out as the test split (default: none)")
    parser.add_argument("--fps", type=int, default=load("recording")["export_fps"])
    parser.add_argument("--action-source", choices=ACTION_SOURCES, required=True,
                        help="whether action is the applied servo command or the requested policy target")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(REFINED_DIR.resolve(strict=True)):
        parser.error(f"Export under {REFINED_DIR}/<name>")
    manifest = export(args.source.resolve(), output, args.fps, args.test_episodes, args.episodes,
                      action_source=args.action_source)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
