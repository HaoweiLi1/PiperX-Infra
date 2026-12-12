"""Repository paths; every module takes the repository root from here."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
# Run outputs, diagnostics and runtime state (not tracked); conclusions go to the owning README.
LOGS_DIR = REPO_ROOT / "logs"
RUNTIME_DIR = LOGS_DIR / "runtime"
# Datasets live on the data drive; `datasets` is a link to ~/hdd1/SocialArm/datasets.
DATASETS_DIR = REPO_ROOT / "datasets"
# Recorded data, only appended to: the recorder's LeRobot datasets real/ and simulated/.
ORIGINAL_DIR = DATASETS_DIR / "original"
# Everything derived from recordings: the training sets of scripts.data_collection.export.
REFINED_DIR = DATASETS_DIR / "refined"
# Model weights live on the data drive; `weights` is a link to ~/hdd1/SocialArm/weights.
WEIGHTS_DIR = REPO_ROOT / "weights"
HF_HOME = WEIGHTS_DIR / "huggingface"  # Download cache of released weights.
FINETUNED_DIR = WEIGHTS_DIR / "finetuned"  # One folder per fine-tuning run: <model>/<MMDD_HHMM>/.
POLICY_CONTRACT = "policy_contract.json"  # Contract file stored next to a fine-tuned checkpoint.
EXTERNAL_DIR = REPO_ROOT / "external"  # Third-party source, registered in external/sources.json.
