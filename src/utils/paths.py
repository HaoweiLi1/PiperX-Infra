"""Repository paths; every module takes the repository root from here."""

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
SHARED_MEMORY_DIR = Path("/dev/shm")
# Run outputs, diagnostics and runtime state (not tracked); conclusions go to the owning README.
LOGS_DIR = REPO_ROOT / "logs"
RUNTIME_DIR = LOGS_DIR / "runtime"
# Datasets live on the data drive; `datasets` is a link to ~/hdd1/PiperX-Infra/datasets.
DATASETS_DIR = REPO_ROOT / "datasets"
# Append-only LeRobot recordings, one directory per dataset.
ORIGINAL_DIR = DATASETS_DIR / "original"
# Everything derived from recordings: the training sets of scripts.data_collection.export.
REFINED_DIR = DATASETS_DIR / "refined"
# Model weights live on the data drive; `weights` is a link to ~/hdd1/PiperX-Infra/weights.
WEIGHTS_DIR = REPO_ROOT / "weights"
HF_HOME = WEIGHTS_DIR / "huggingface"  # Download cache of released weights.
FINETUNED_DIR = WEIGHTS_DIR / "finetuned"  # One folder per fine-tuning run: <model>/<MMDD_HHMM>/.
POLICY_CONTRACT = "policy_contract.json"  # Contract file stored next to a fine-tuned checkpoint.
EXTERNAL_DIR = REPO_ROOT / "external"  # Third-party source, registered in external/sources.json.
URDF_PACKAGE_DIR = EXTERNAL_DIR / "agx_arm_urdf/piper_x"
URDF_PATH = URDF_PACKAGE_DIR / "urdf/piper_x_description.urdf"


def recording_path(root: Path, name: str) -> Path:
    """Resolve a single dataset name under the recording root."""
    if not isinstance(name, str) or not name.strip() or Path(name).name != name or name == "..":
        raise ValueError("Enter one dataset name, without a path")
    return root / name


def record_path(directory: Path, suffix: str = "", now: datetime | None = None) -> Path:
    """Create and return a new MMDD_HHMM directory, or an empty file when suffix is supplied.

    Same-minute collisions append _2, _3, and so on. Measurement timestamps are unaffected.
    """
    zone = timezone(timedelta(hours=8), "Asia/Singapore")
    stamp = (now or datetime.now(zone)).astimezone(zone).strftime("%m%d_%H%M")
    directory.mkdir(parents=True, exist_ok=True)
    sequence = 1
    while True:
        name = stamp if sequence == 1 else f"{stamp}_{sequence}"
        path = directory / (name + suffix)
        try:
            if suffix:
                path.touch(exist_ok=False)
            else:
                path.mkdir()
        except FileExistsError:
            sequence += 1
            continue
        return path


def atomic_write_json(path, value, *, indent: int | None = 2) -> None:
    """Write value as JSON so that a reader sees the old file or the new one, never a partial write.

    NaN and infinity are rejected. Missing parent directories are created.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    text = json.dumps(value, indent=indent, ensure_ascii=False, allow_nan=False)
    temporary.write_text(text + "\n")
    os.replace(temporary, path)
