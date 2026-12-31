"""The fine-tuning recipes of pi0.5 and LaWAM as LeRobot training commands, and the contract of their checkpoints.

Input: the settings of config/bench.yaml, a training set in the recorded layout (src/utils/dataset.py: the views,
`observation.state` and `action` of six joint radians and the jaw opening in metres, at `data.fps`) and a base
checkpoint. Output: the step schedule, the command of one run, the record that identifies its inputs and the
serving contract. Both models learn joint offsets from the measured joints of a chunk's first frame (the jaw
stays absolute), normalized by the training set's q01/q99; served, they return absolute targets again. pi0.5
trains LoRA adapters in its language model and its other modules fully; LaWAM keeps its official freezing and
additionally reads the measured state. Nothing here starts a process.
"""

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

from src.utils.dataset import ACTION_CONTRACT, ACTION_SOURCES, TRAINING_SCHEMA, validate_layout
from src.utils.paths import REPO_ROOT, WEIGHTS_DIR

MODELS = ("pi05", "lawam")
TRAINER = "bench.trainer"  # The module every training process runs.
SMOKE_STEPS = 200  # Steps of a `--smoke` run, which checks the pipeline and saves no optimizer state.


def view_keys(data: dict) -> tuple[list[str], list[str]]:
    """Return the dataset keys of the primary and the wrist views."""
    return ([f"observation.images.{view}" for view in data["primary_views"]],
            [f"observation.images.{view}" for view in data["wrist_views"]])


def admit_dataset(root: Path, data: dict, horizon: int = 1) -> dict:
    """Check that this is the train split of an export with the recipe's rate, views and value names, and that an
    episode holds a complete chunk of `horizon` frames; return its info."""
    root = root.resolve()
    if root.name != "train" or not (root.parent / "manifest.json").is_file():
        raise ValueError(f"{root} is not the train split of an export (scripts.data_collection.export)")
    info = json.loads((root / "meta/info.json").read_text())
    primary, wrist = view_keys(data)
    validate_layout(info, primary + wrist, fps=data["fps"])
    manifest = json.loads((root.parent / "manifest.json").read_text())
    episodes = manifest["splits"]["train"]
    action_source = manifest.get("action_source")
    if (manifest["schema"] != TRAINING_SCHEMA or manifest["fps"] != info["fps"]
            or action_source not in ACTION_SOURCES
            or manifest["robot_type"] != info["robot_type"] or len(episodes) != info["total_episodes"]
            or sum(row["frames"] for row in episodes) != info["total_frames"]):
        raise ValueError("Training manifest does not match the train split")
    names = info["features"]["action"]["names"]
    if not all(any(token in name for name in names) for token in data["absolute_action_names"]):
        raise ValueError(f"Action names {names} lack {data['absolute_action_names']}")
    longest = max(row["frames"] for row in episodes)
    if longest < horizon:  # LeRobot takes the relative-action statistics from complete chunks only.
        raise ValueError(f"No train episode holds a complete chunk of {horizon} frames; the longest has {longest}")
    return dict(info, action_source=action_source)


def split_digest(dataset: Path) -> str:
    """Return the digest that names one exported split: its export manifest (the recorded episodes it came from)
    and its metadata."""
    digest = hashlib.sha256((dataset.parent / "manifest.json").read_bytes())
    digest.update((dataset / "meta/info.json").read_bytes())
    return digest.hexdigest()


def schedule(config: dict, name: str, steps: int | None = None, *, smoke: bool = False) -> dict:
    """Turn the update budget into steps of `micro_batch` frames per GPU and accumulation-aligned saves."""
    budget, run, model = config["budget"], config["run"], config[name]
    frames_per_step = model["micro_batch"] * run["gpus"]
    if budget["global_batch"] % frames_per_step:
        raise ValueError("global_batch must be a multiple of micro_batch x gpus")
    accumulation = budget["global_batch"] // frames_per_step
    default_steps = SMOKE_STEPS if smoke else budget["updates"] * accumulation
    micro_steps = default_steps if steps is None else steps
    if micro_steps < accumulation or micro_steps % accumulation:
        raise ValueError("steps must be a positive multiple of gradient accumulation")
    updates = micro_steps // accumulation
    warmup = round(model["warmup_fraction"] * updates) * accumulation
    # A smoke run only needs its final inference checkpoint; a full run keeps `checkpoints` resumable saves.
    save_every = 0 if smoke else -(-updates // run["checkpoints"]) * accumulation
    return dict(accumulation=accumulation, optimizer_updates=updates, micro_steps=micro_steps,
                warmup_micro_steps=warmup, save_every=save_every, frames=micro_steps * frames_per_step)


def launcher(gpus: int) -> list[str]:
    """Return the start of a training command: one process, or one per GPU under Accelerate."""
    if gpus == 1:
        return [sys.executable, "-m", TRAINER]
    # A free port: several jobs can share one computer.
    return [sys.executable, "-m", "accelerate.commands.launch", "--multi_gpu", f"--num_processes={gpus}",
            "--main_process_port=0", "-m", TRAINER]


def command(name: str, dataset: Path, base: Path, output: Path, config: dict, steps: int | None = None, *,
            smoke: bool = False, tokenizer: Path | None = None) -> list[str]:
    """Return the LeRobot training command of one run of `name`; `tokenizer` is pi0.5's local tokenizer."""
    data, run, model = config["data"], config["run"], config[name]
    plan = schedule(config, name, steps, smoke=smoke)
    primary, wrist = view_keys(data)
    flag = {True: "true", False: "false"}
    shared = [*launcher(run["gpus"]), f"--policy.type={name}", f"--policy.pretrained_path={base}",
              "--policy.device=cuda", "--policy.push_to_hub=false",
              f"--policy.optimizer_lr={model['learning_rate']}",
              f"--policy.scheduler_warmup_steps={plan['warmup_micro_steps']}",
              f"--policy.scheduler_decay_steps={plan['micro_steps']}",
              f"--policy.scheduler_decay_lr={model['final_learning_rate']}",
              f"--dataset.repo_id={dataset.parent.name}_{dataset.name}", f"--dataset.root={dataset}",
              "--dataset.image_transforms.enable=true",
              f"--dataset.image_transforms.tfs={json.dumps(data['image_transforms'])}",
              f"--output_dir={output / 'run'}", f"--job_name={name}", f"--steps={plan['micro_steps']}",
              f"--batch_size={model['micro_batch']}",
              f"--accelerator.gradient_accumulation.steps={plan['accumulation']}",
              f"--accelerator.mixed_precision={run['mixed_precision']}",
              f"--num_workers={model['workers']}", "--log_freq=50", f"--save_freq={plan['save_every']}",
              "--env_eval_freq=0", "--wandb.enable=false", f"--seed={json.dumps(run['seed'])}"]
    if name == "pi05":
        return [*shared, "--policy.dtype=bfloat16", "--policy.gradient_checkpointing=true",
                "--policy.freeze_vision_encoder=false", f"--policy.compile_model={flag[model['compile_model']]}",
                "--policy.compile_mode=default", f"--policy.chunk_size={model['action_horizon']}",
                f"--policy.n_action_steps={model['executed_actions']}", "--policy.use_relative_actions=true",
                f"--policy.relative_exclude_joints={json.dumps(data['absolute_action_names'])}",
                f"--policy.text_tokenizer_name={tokenizer}",
                "--peft.method_type=LORA", f"--peft.r={model['lora_rank']}",
                f"--peft.lora_alpha={model['lora_alpha']}", f"--peft.target_modules={model['lora_targets']}",
                f"--peft.full_training_modules={json.dumps(model['full_training_modules'])}"]
    mapping = json.dumps({"VISUAL": "IDENTITY", "STATE": data["normalization"], "ACTION": data["normalization"]})
    # A root-relative path also satisfies LaWAM's two-component model identifier format.
    backbone = WEIGHTS_DIR.relative_to(REPO_ROOT) / model["backbone"]["directory"]
    return [*shared, f"--policy.base_vlm={backbone}", f"--policy.action_horizon={model['action_horizon']}",
            f"--policy.n_action_steps={model['executed_actions']}",
            f"--policy.primary_image_features={json.dumps(primary)}",
            f"--policy.wrist_image_features={json.dumps(wrist)}", f"--policy.lam_image_feature={primary[0]}",
            f"--policy.normalization_mapping={mapping}",
            f"--policy.optimizer_betas={json.dumps(model['betas'])}", f"--policy.optimizer_eps={model['eps']}",
            f"--policy.optimizer_weight_decay={model['weight_decay']}",
            f"--policy.optimizer_grad_clip_norm={model['grad_clip_norm']}",
            f"--policy.flow_use_state={flag[model['flow_use_state']]}",
            f"--policy.clip_normalized_actions={flag[model['clip_normalized_actions']]}",
            f"--policy.pre_snap_gripper_action={flag[model['pre_snap_gripper_action']]}",
            f"--policy.binarize_gripper_action={flag[model['binarize_gripper_action']]}",
            f"--parallelism.dp_shard={run['gpus']}",
            f"--accelerator.fsdp.ignored_modules={model['fsdp_ignore_fp32']}"]


def provenance(name: str, run_command: list[str], dataset: Path, base: Path, config: dict, info: dict,
               sample_indices: Path | None, instruction_mode: str, steps: int | None = None, *,
               smoke: bool = False) -> dict:
    """Return the record of one run: its command, its budget and the digests that identify its inputs."""
    plan = schedule(config, name, steps, smoke=smoke)
    packages = ("lerobot", "torch", "transformers", "accelerate", *(("peft",) if name == "pi05" else ()))
    return dict(model=name, command=run_command, dataset=str(dataset), base=str(base),
                sample_indices=str(sample_indices) if sample_indices else None,
                instruction_mode=instruction_mode, weights_only=smoke, recipe=config,
                microiterations=plan["micro_steps"], optimizer_updates=plan["optimizer_updates"],
                accumulation=plan["accumulation"], gpus=config["run"]["gpus"], frames=plan["frames"],
                frame_equivalent_epochs=plan["frames"] / info["total_frames"],
                split_sha256=split_digest(dataset),
                base_config_sha256=hashlib.sha256((base / "config.json").read_bytes()).hexdigest(),
                packages={package: importlib.metadata.version(package) for package in packages},
                normalization_source="training split, chunk-relative actions", returncode=None)


def contract(config: dict, info: dict, dataset: Path, instruction_mode: str) -> dict:
    """Return the serving contract stored next to every checkpoint of a run (bench.server reads it)."""
    primary, wrist = view_keys(config["data"])
    return dict(action_contract=ACTION_CONTRACT, action_source=info["action_source"],
                inference="chunk", fps=info["fps"], dataset=str(dataset),
                robot_type=info["robot_type"], views=sorted(primary + wrist),
                instruction_mode=instruction_mode, neutral_instruction=config["data"]["neutral_instruction"])
