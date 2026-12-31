"""Serve one fine-tuned checkpoint on loopback as a policy server (bench/server.py).

    python -m scripts.bench.serve weights/finetuned/pi05/<run>/run/checkpoints/last/pretrained_model

Input: a checkpoint folder with its `policy_contract.json` (written by scripts.bench.finetune). Output: a
server of `piperx-infra-policy` on 127.0.0.1 at `policy_server` of config/ports.yaml; scripts.bench.run_policy
is its client. Opens one GPU model and no hardware.
"""

import argparse
import os

# Conda OpenCV's JPEG library must load before LeRobot imports pip Pillow, which bundles another one.
import cv2  # noqa: F401

from bench.server import load_policy, serve
from src.utils.config import load
from src.utils.paths import HF_HOME


def main() -> None:
    """Load one checkpoint and serve it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="checkpoint folder with its policy_contract.json")
    parser.add_argument("--port", type=int, default=load("ports")["policy_server"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execute-steps", type=int,
                        help="chunk actions run per prediction; defaults to the trained value")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    policy, contract = load_policy(args.checkpoint, args.device, args.execute_steps)
    serve(policy, {"checkpoint": args.checkpoint, "sampling_protocol": "request-seed", **contract}, args.port)


if __name__ == "__main__":
    main()
