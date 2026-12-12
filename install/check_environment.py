"""Check the SocialArm environment: Python, pinned packages, native imports and GPU.

Run from the repository root in the activated environment: python -m install.check_environment.
The pins are those of install/environment-socialarm.yaml.
Prints one line per check and exits with status 1 when a check fails. Starts nothing.
"""

import importlib.metadata as metadata
import re
import sys
from pathlib import Path

import yaml
from packaging.utils import canonicalize_name

from src.camera.camera import SDK
from src.utils.paths import REPO_ROOT
from src.utils.robot_model import URDF_PATH

ENVIRONMENT = REPO_ROOT / "install/environment-socialarm.yaml"


def pinned_requirements() -> dict:
    """Return {canonical package name: version} from the environment YAML pip section."""
    pins = {}
    environment = yaml.safe_load(ENVIRONMENT.read_text())
    requirements = next(item["pip"] for item in environment["dependencies"] if isinstance(item, dict))
    for line in requirements:
        match = re.fullmatch(r"([A-Za-z0-9_.\-]+)==(\S+)", line.strip())
        if match:
            pins[canonicalize_name(match[1])] = match[2]
    return pins


def version_mismatches() -> list:
    """Return (package, pinned, installed) for every pin the environment does not satisfy."""
    installed = {canonicalize_name(d.metadata["Name"]): d.version for d in metadata.distributions()}
    return [
        (name, version, installed.get(name))
        for name, version in pinned_requirements().items()
        if installed.get(name) != version
    ]


def missing_resources() -> list[str]:
    """Return missing workstation inputs outside the Python environment, without opening devices."""
    paths = (URDF_PATH, SDK)
    return [str(path) for path in paths if not path.is_file()]


def main():
    """Print one line per check; exit with status 1 when one fails."""
    import torch
    # Torch-first exposes an incompatible C++ runtime that cv2-first can conceal.
    import cv2

    resources, mismatches = missing_resources(), version_mismatches()
    rows: list[tuple[str, bool, object]] = [
        ("External resources", not resources, resources or "URDF and camera SDK present"),
        ("Python 3.12 conda", sys.version_info[:2] == (3, 12) and (Path(sys.prefix) / "conda-meta").exists(),
         sys.prefix),
        ("Pinned packages", not mismatches, mismatches or f"all match {ENVIRONMENT.relative_to(REPO_ROOT)}"),
        ("Torch/OpenCV native imports", True, f"torch {torch.__version__}, cv2 {cv2.__version__}"),
        ("CUDA", torch.cuda.is_available(),
         torch.cuda.get_device_name(0) if torch.cuda.is_available() else "not available"),
    ]
    for name, ok, detail in rows:
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")
    sys.exit(0 if all(ok for _, ok, _ in rows) else 1)


if __name__ == "__main__":
    main()
