"""Start one fine-tuning run of pi0.5 or LaWAM and write the contract of its checkpoints.

Input: a model name, a training set (data_collection.export `train`), a base checkpoint folder of
`python -m install.weights`, and optionally the sample starts of bench.sampling. Output:
weights/finetuned/<model>/<MMDD_HHMM>/ with LeRobot's `run/`, `provenance.json` (command, budget, input
digests, every attempt), the training logs, and `policy_contract.json` next to every saved checkpoint. The
training processes (bench.trainer) run under this one, which restarts them from the last saved step
after one of the two transient crashes that were observed.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

from bench import recipe
from src.utils.jsonio import atomic_write_json
from src.utils.paths import HF_HOME, POLICY_CONTRACT, REPO_ROOT

# Crashes seen in long runs that a new process survives: a CUDA illegal access and an interpreter SIGSEGV
# under data-parallel training. Anything else ends the run.
RESTARTABLE_CRASHES = {"CUDA illegal memory access": b"CUDA error: an illegal memory access was encountered",
                       "Training process SIGSEGV": b"Signal 11 (SIGSEGV)"}


def latest_checkpoint(output: Path) -> tuple[Path, int]:
    """Read the step from LeRobot's pointer to the last fully written checkpoint."""
    checkpoint = (output / "run/checkpoints/last").resolve(strict=True)
    state = json.loads((checkpoint / "training_state/training_step.json").read_text())
    return checkpoint / "pretrained_model", state["step"]


def local_tokenizer_base(base: Path, tokenizer: Path, output: Path) -> Path:
    """Write a per-run copy of the pi0.5 base settings that names the local tokenizer; the weights are linked.

    The released settings name a gated Hugging Face repository for the tokenizer.
    """
    from transformers import AutoTokenizer

    AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    wrapper = output / "base"
    wrapper.mkdir()
    (wrapper / "model.safetensors").symlink_to((base / "model.safetensors").resolve(strict=True))
    config = json.loads((base / "config.json").read_text())
    config["text_tokenizer_name"] = str(tokenizer)
    (wrapper / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    processor = json.loads((base / "policy_preprocessor.json").read_text())
    for step in processor["steps"]:
        if step["registry_name"] == "tokenizer_processor":
            step["config"]["tokenizer_name"] = str(tokenizer)
    (wrapper / "policy_preprocessor.json").write_text(json.dumps(processor, indent=2) + "\n")
    shutil.copyfile(base / "policy_postprocessor.json", wrapper / "policy_postprocessor.json")
    return wrapper


def train(output: Path, record: dict) -> None:
    """Run the recorded command; restart a known transient crash from the last save if training got further."""
    environment = dict(os.environ, HF_HOME=str(HF_HOME), TOKENIZERS_PARALLELISM="false",
                       HF_HUB_DISABLE_XET="1", SOCIALARM_BENCH_MODEL=record["model"],
                       SOCIALARM_INSTRUCTION_MODE=record["instruction_mode"],
                       SOCIALARM_POLICY_CONTRACT=json.dumps(record["policy_contract"]))
    if record["sample_indices"]:
        environment["SOCIALARM_TRAIN_INDICES"] = record["sample_indices"]
    if record["weights_only"]:
        environment["SOCIALARM_SMOKE_WEIGHTS_ONLY"] = "1"
    attempts = record.setdefault("attempts", [])
    command, previous_step = record["command"], 0
    while True:
        log = output / ("train.log" if not attempts else f"train_attempt_{len(attempts) + 1}.log")
        attempt = dict(command=command, log=str(log), resume_step=previous_step, returncode=None)
        attempts.append(attempt)
        record["returncode"] = None
        atomic_write_json(output / "provenance.json", record)
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=REPO_ROOT, env=environment, stdout=stream,
                                    stderr=subprocess.STDOUT)
        attempt["returncode"] = record["returncode"] = result.returncode
        atomic_write_json(output / "provenance.json", record)
        if not result.returncode:
            return
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 16_384))
            tail = stream.read()
        crash = next((name for name, marker in RESTARTABLE_CRASHES.items() if marker in tail), None)
        if not crash or not (output / "run/checkpoints/last").exists():
            raise RuntimeError(f"Training failed ({result.returncode}); see {log}")
        checkpoint, saved_step = latest_checkpoint(output)
        if saved_step <= previous_step:
            raise RuntimeError(f"Training failed ({result.returncode}) without new progress; see {log}")
        print(f"{crash}; restarting from saved step {saved_step}. Log: {log}", flush=True)
        previous_step = saved_step
        command = [*recipe.launcher(record["gpus"]), f"--config_path={checkpoint / 'train_config.json'}",
                   "--resume=true"]


def finetune(name: str, dataset: Path, base: Path, output: Path, config: dict, *, tokenizer: Path | None = None,
             sample_indices: Path | None = None, instruction_mode: str = "scenario", steps: int | None = None,
             smoke: bool = False) -> list[Path]:
    """Run one fine-tune into the new folder `output`; return its checkpoints, each with its contract."""
    info = recipe.admit_dataset(dataset, config["data"])
    if json.loads((base / "config.json").read_text())["type"] != name:
        raise ValueError(f"{base} is not a {name} checkpoint")
    steps = recipe.SMOKE_STEPS if smoke and steps is None else steps
    trained_from = local_tokenizer_base(base, tokenizer, output) if name == "pi05" else base
    command = recipe.command(name, dataset, trained_from, output, config, steps, smoke=smoke, tokenizer=tokenizer)
    record = recipe.provenance(name, command, dataset, base, config, info, sample_indices, instruction_mode,
                               steps, smoke=smoke)
    print(f"Training: {output}; {record['microiterations']} micro-steps, {record['optimizer_updates']} updates",
          flush=True)
    record["policy_contract"] = recipe.contract(config, info, dataset, instruction_mode)
    train(output, record)
    _, final_step = latest_checkpoint(output)
    if final_step != record["microiterations"]:
        raise ValueError(f"Expected the final checkpoint at {record['microiterations']}, found {final_step}")
    checkpoints = sorted(path / "pretrained_model" for path in (output / "run/checkpoints").iterdir()
                         if path.name.isdigit())
    for checkpoint in checkpoints:
        if json.loads((checkpoint / POLICY_CONTRACT).read_text()) != record["policy_contract"]:
            raise ValueError(f"Incorrect policy contract at {checkpoint}")
    return checkpoints
