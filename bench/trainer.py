"""The process of one fine-tuning run: LeRobot's trainer with this repository's training-set preparation.

    python -m bench.trainer <LeRobot training arguments>      (started by bench.run, one per GPU)

Input: LeRobot training arguments and environment variables set by bench.run: PIPERX_INFRA_BENCH_MODEL
(`pi05` or `lawam`), PIPERX_INFRA_INSTRUCTION_MODE (`scenario` keeps each episode's task text, `neutral` replaces
it with `data.neutral_instruction`), PIPERX_INFRA_POLICY_CONTRACT (checkpoint metadata),
PIPERX_INFRA_TRAIN_INDICES (optional file of bench.sampling) and
PIPERX_INFRA_SMOKE_WEIGHTS_ONLY (`1` saves no optimizer state). Output: LeRobot's run directory. In this process
only, LeRobot functions are wrapped before training starts: the dataset factory replaces the training set's
action statistics with those of chunk-relative actions and installs the selected starts, and for LaWAM the
processor factory inserts the paired relative/absolute action steps around its normalizer (pi0.5 has them
built in). The steps are serialized with every checkpoint, so a loaded checkpoint turns predicted offsets back
into absolute targets from the measured state. Units follow the dataset: joints in radians, the jaw in metres.
"""

import json
import os
from pathlib import Path

from bench.sampling import install_sampler
from src.utils.config import load
from src.utils.paths import POLICY_CONTRACT, atomic_write_json


def install_instruction_mode(trainer, mode: str, neutral_instruction: str) -> None:
    """Keep each sample's task text or replace it with the same instruction for every sample."""
    if mode == "scenario":
        return
    if mode != "neutral":
        raise ValueError(f"Unknown instruction mode: {mode}")
    original = trainer._preprocess_dataset_batch
    announced = False

    def preprocess(batch, *args, **kwargs):
        nonlocal announced
        batch = dict(batch)
        task = batch["task"]
        batch["task"] = [neutral_instruction] * len(task) if isinstance(task, (tuple, list)) else neutral_instruction
        if not announced:
            print(f"Training instruction mode: neutral; text: {neutral_instruction}", flush=True)
            announced = True
        return original(batch, *args, **kwargs)

    trainer._preprocess_dataset_batch = preprocess


def numeric_statistics_inputs(dataset) -> dict:
    """Read the three numeric Arrow columns in bulk, preserving the selected episode order."""
    names = ["action", "observation.state", "episode_index"]
    table = dataset.hf_dataset.select_columns(names).with_format("arrow")[:]
    action_dim = dataset.meta.features["action"]["shape"][0]
    state_dim = dataset.meta.features["observation.state"]["shape"][0]
    return {"action": table["action"].combine_chunks().flatten().to_numpy().reshape(-1, action_dim),
            "observation.state": table["observation.state"].combine_chunks().flatten().to_numpy()
                                                           .reshape(-1, state_dim),
            "episode_index": table["episode_index"].combine_chunks().to_numpy()}


def prepare_training_dataset(trainer, data: dict) -> None:
    """Install the relative-action statistics and the optional sample list before the trainer makes its loaders."""
    from lerobot.datasets.compute_stats import compute_relative_action_stats
    from lerobot.utils.constants import ACTION

    original = trainer.make_train_eval_datasets
    install_instruction_mode(trainer, os.environ["PIPERX_INFRA_INSTRUCTION_MODE"], data["neutral_instruction"])

    def make_datasets(cfg):
        dataset, evaluation = original(cfg)
        if not cfg.resume:
            horizon = cfg.policy.chunk_size if cfg.policy.type == "pi05" else cfg.policy.action_horizon
            dataset.meta.stats[ACTION] = compute_relative_action_stats(
                numeric_statistics_inputs(dataset), dataset.meta.features, chunk_size=horizon,
                exclude_joints=data["absolute_action_names"])
        index_path = os.environ.get("PIPERX_INFRA_TRAIN_INDICES")
        if index_path:
            install_sampler(trainer, Path(cfg.dataset.root), Path(index_path))
        return dataset, evaluation

    trainer.make_train_eval_datasets = make_datasets

    if os.environ.get("PIPERX_INFRA_SMOKE_WEIGHTS_ONLY") == "1":
        from lerobot.common import train_utils

        save_state = train_utils.save_training_state

        def save_without_optimizer(checkpoint_dir, step, cfg, optimizer=None, scheduler=None, accelerator=None,
                                   *, sharded=False, model=None):
            """A smoke checkpoint checks inference loading; it cannot resume optimizer training."""
            return save_state(checkpoint_dir, step, cfg, optimizer=None, scheduler=scheduler,
                              accelerator=accelerator, sharded=sharded, model=model)

        train_utils.save_training_state = save_without_optimizer


def add_relative_actions(preprocessor, postprocessor, action_names: list[str], absolute_names: list[str]) -> None:
    """Convert actions to offsets just before normalization and back to absolute after unnormalization."""
    from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep
    from lerobot.processor.relative_action_processor import (
        AbsoluteActionsProcessorStep,
        RelativeActionsProcessorStep,
    )

    relative = RelativeActionsProcessorStep(enabled=True, exclude_joints=list(absolute_names),
                                            action_names=list(action_names))
    steps = list(preprocessor.steps)
    steps.insert([isinstance(step, NormalizerProcessorStep) for step in steps].index(True), relative)
    preprocessor.steps = steps
    steps = list(postprocessor.steps)
    steps.insert([isinstance(step, UnnormalizerProcessorStep) for step in steps].index(True) + 1,
                 AbsoluteActionsProcessorStep(enabled=True, relative_step=relative))
    postprocessor.steps = steps


def install_lawam_relative_actions(absolute_names: list[str]) -> None:
    """Make LaWAM's processor factory add the relative-action pair to the processors it builds."""
    from lerobot.policies.lawam import processor_lawam

    build_processors = processor_lawam.make_lawam_pre_post_processors

    def relative_processors(config, dataset_stats=None, dataset_meta=None, rename_map=None):
        preprocessor, postprocessor = build_processors(config, dataset_stats=dataset_stats,
                                                       dataset_meta=dataset_meta, rename_map=rename_map)
        meta = dataset_meta if dataset_meta is not None else config._runtime_dataset_meta
        add_relative_actions(preprocessor, postprocessor, meta.features["action"]["names"], absolute_names)
        return preprocessor, postprocessor

    processor_lawam.make_lawam_pre_post_processors = relative_processors


def install_checkpoint_contract(trainer, contract: dict) -> None:
    """Publish the contract on the main rank, immediately before LeRobot advances the last pointer."""
    update_last = trainer.update_last_checkpoint

    def publish(checkpoint_dir):
        atomic_write_json(checkpoint_dir / "pretrained_model" / POLICY_CONTRACT, contract)
        return update_last(checkpoint_dir)

    trainer.update_last_checkpoint = publish


def main() -> None:
    """Wrap LeRobot's factories for this run's model, then hand over to LeRobot's training main."""
    # Conda OpenCV's JPEG library must load before LeRobot imports pip Pillow, which bundles another one.
    import cv2  # noqa: F401
    from lerobot.scripts import lerobot_train

    data = load("bench")["data"]
    install_checkpoint_contract(lerobot_train, json.loads(os.environ["PIPERX_INFRA_POLICY_CONTRACT"]))
    prepare_training_dataset(lerobot_train, data)
    if os.environ["PIPERX_INFRA_BENCH_MODEL"] == "lawam":
        install_lawam_relative_actions(data["absolute_action_names"])
    lerobot_train.main()


if __name__ == "__main__":
    main()
