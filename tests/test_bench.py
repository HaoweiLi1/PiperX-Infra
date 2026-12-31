"""Bench checks: the policy client and server, the model as a policy on the servo, and the fine-tuning recipes
of pi0.5 and LaWAM (schedule, commands, sample starts, relative actions, restart, checkpoint contract). No
checkpoint, no GPU, no training process.

    pytest tests/test_bench.py [-k "name words"]
"""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2  # noqa: F401  Loads Conda's JPEG library before LeRobot imports Pillow (install/README.md).
import numpy as np
import pytest

from bench.server import LeRobotPolicy
from src.policy.model import PolicyClient


def test_model_actions_are_validated_and_the_owned_socket_is_closed(monkeypatch):
    from openpi_client import websocket_client_policy

    class Client:
        def __init__(self, **kwargs):
            self._ws = self
            self.closed = False
            self.actions = np.zeros((10, 7))

        def get_server_metadata(self):
            return {"model": "test-client"}

        def infer(self, observation):
            return {"actions": self.actions}

        def close(self):
            self.closed = True

    client = Client()
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", lambda **kwargs: client)
    monkeypatch.setattr("src.policy.model.urllib.request.urlopen", lambda *args, **kwargs: nullcontext())
    policy = PolicyClient()
    assert policy.infer({}).shape == (10, 7)
    assert policy.metadata == {"model": "test-client"}
    for invalid in (np.zeros((0, 7)), np.zeros((2, 6)), np.full((2, 7), np.nan)):
        client.actions = invalid
        with pytest.raises(ValueError, match="finite"):
            policy.infer({})
    policy.close()
    assert client.closed


def test_seeded_episodes_reproduce_sampling_despite_other_client_requests(monkeypatch):
    import torch
    from openpi_client import websocket_client_policy

    class Model:
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

        def predict_action_chunk(self, batch):
            keys = {"task", "observation.images.fixed", "observation.images.wrist", "observation.state"}
            assert set(batch) == keys and batch["task"] == ["stack"]
            # A picture arrives height x width x 3 in 0..255 and reaches the model 3 x height x width in 0..1.
            assert batch["observation.images.fixed"].shape == (1, 3, 4, 5)
            assert float(batch["observation.images.fixed"].max()) == 1.0
            assert batch["observation.state"].shape == (1, 7)
            return torch.randn(1, 10, 7)

    model = Model()
    server = LeRobotPolicy(model, lambda batch: batch, lambda actions: actions, "chunk")

    class Client:
        def __init__(self, **kwargs):
            self._ws = self

        def get_server_metadata(self):
            return {"sampling_protocol": "request-seed"}

        def infer(self, observation):
            return server.infer(observation)

        def close(self):
            pass

    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", Client)
    monkeypatch.setattr("src.policy.model.urllib.request.urlopen", lambda *args, **kwargs: nullcontext())
    first = PolicyClient(sampling_seed=7)
    repeat = PolicyClient(sampling_seed=7)
    other = PolicyClient(sampling_seed=8)
    image = np.full((4, 5, 3), 255, np.uint8)
    observation = {"task": "stack", "observation.images.fixed": image, "observation.images.wrist": image,
                   "observation.state": np.zeros(7, np.float32)}
    for _ in range(3):
        expected = first.infer(observation)
        assert not np.array_equal(expected, other.infer(observation))
        server.infer({k: v for k, v in observation.items()})
        np.testing.assert_array_equal(expected, repeat.infer(observation))
    assert "sampling_seed" not in observation
    server.reset()
    assert model.resets == 1
    with pytest.raises(ValueError, match="nonnegative integer"):
        server.infer({**observation, "sampling_seed": -1})


def test_select_action_inference_returns_one_action_of_the_policys_own_queue():
    import torch

    class Model:
        def select_action(self, batch):
            torch.testing.assert_close(batch["observation.state"], torch.arange(7.0)[None])
            return torch.ones(1, 7)

    server = LeRobotPolicy(Model(), lambda batch: batch, lambda actions: actions, "select_action")
    response = server.infer({"task": "stack", "observation.images.fixed": np.zeros((4, 5, 3), np.uint8),
                             "observation.state": np.arange(7, dtype=np.float32)})
    assert response["actions"].shape == (1, 7)


@pytest.mark.parametrize("name", ["pi05", "lawam"])
def test_a_served_chunk_starts_one_period_after_the_command_paired_with_the_observation(tmp_path, monkeypatch, name):
    """Label 0 of a same-tick servo command was played one period late. Only that source is aligned, and once."""
    import torch
    from lerobot.policies.lawam.configuration_lawam import LaWAMConfig
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.processor import AbsoluteActionsProcessorStep, DeviceProcessorStep, RelativeActionsProcessorStep
    from lerobot.processor.factory import make_policy_processor_pipelines

    from bench.server import load_policy
    from src.policy.model import ModelPolicy
    from src.utils.config import load
    from src.utils.dataset import ACTION_CONTRACT, VALUE_NAMES
    from src.utils.paths import POLICY_CONTRACT

    recipe = load("bench")[name]
    trained, horizon = recipe["executed_actions"], recipe["action_horizon"]

    class Network:
        """Predict label i as 0.01 i: a joint offset in radians and an absolute jaw opening in metres."""

        def __init__(self, config):
            self.config, self.queue = config, []

        @classmethod
        def from_pretrained(cls, source, config):
            return cls(config)

        def eval(self):
            pass

        def count_queued_actions(self):
            return len(self.queue)

        def predict_action_chunk(self, batch):
            steps = self.config.action_horizon if name == "lawam" else self.config.chunk_size
            return 0.01 * torch.arange(steps)[None, :, None].expand(1, steps, 7)

        def select_action(self, batch):
            self.queue = self.queue or list(self.predict_action_chunk(batch)[0, :self.config.n_action_steps])
            return self.queue.pop(0)[None]

    monkeypatch.setattr("lerobot.policies.factory.get_policy_class", lambda policy_type: Network)
    relative = RelativeActionsProcessorStep(enabled=True, exclude_joints=["gripper"], action_names=VALUE_NAMES)
    for pipeline in make_policy_processor_pipelines(
            [relative, DeviceProcessorStep(device="cpu")],
            [AbsoluteActionsProcessorStep(enabled=True, relative_step=relative)]):
        pipeline.save_pretrained(tmp_path)

    def serve(declared, steps=trained, length=horizon, **options):
        """Load a checkpoint of this declaration, trained steps and horizon as the server does."""
        size = dict(action_horizon=length) if name == "lawam" else dict(chunk_size=length)
        (LaWAMConfig if name == "lawam" else PI05Config)(device="cpu", n_action_steps=steps, **size).save_pretrained(
            tmp_path)
        (tmp_path / POLICY_CONTRACT).write_text(json.dumps(dict(
            action_contract=ACTION_CONTRACT, inference="chunk", fps=10, instruction_mode="scenario", **declared)))
        return load_policy(str(tmp_path), "cpu", **options)

    state = np.array([0.1, 1.0, -1.0, 1.2, 0.0, 0.0, 0.05], np.float32)
    limits = np.tile([-3.0, 3.0], (6, 1)), 0.1
    same_tick = dict(action_source="servo_command")
    for unknown in ({}, dict(action_source=None), dict(action_source="delta")):
        with pytest.raises(ValueError, match="action_source"):
            serve(unknown)
    for declared, first in ((same_tick, 1), (dict(action_source="policy_target"), 0)):
        server, metadata = serve(declared)
        model = SimpleNamespace(metadata=metadata, infer=lambda request: server.infer(request)["actions"])
        policy = ModelPolicy(model, lambda row: {"observation.state": state}, "wave", *limits)
        for observed_s in (5.0, 5.0 + trained / 10):  # Every chunk is aligned alike.
            row = dict(t_s=observed_s, command_rad=state[:6], command_gripper_m=state[6])
            action = policy.act(row, observed_s)
            labels = np.arange(first, horizon)
            np.testing.assert_allclose(policy.raw[:, :6], state[:6] + 0.01 * labels[:, None], atol=1e-6)
            np.testing.assert_allclose(policy.raw[:, 6], 0.01 * labels, atol=1e-6)
            assert (metadata["chunk_size"], metadata["n_action_steps"]) == (len(policy.raw), trained)
            assert len(action.joints_rad) - 1 == trained
            assert action.start_s + action.period_s == pytest.approx(observed_s + 0.1)
            np.testing.assert_allclose(action.at(observed_s).joints_rad, state[:6])
            np.testing.assert_allclose(action.at(observed_s + 0.1).joints_rad, policy.raw[0, :6])
            assert policy.next_s == pytest.approx(observed_s + trained / 10)
        # Everything the server delivers can be executed, and nothing more.
        _, longest = serve(declared, execute_steps=horizon - first)
        assert longest["n_action_steps"] == longest["chunk_size"] == horizon - first
        for refused in (0, horizon - first + 1):
            with pytest.raises(ValueError, match=f"Cannot execute {refused} actions .* {horizon - first} available"):
                serve(declared, execute_steps=refused)

    # A trained step count or horizon that leaves too few actions is refused at load, not served short or empty.
    with pytest.raises(ValueError, match=f"Cannot execute {horizon} actions .* {horizon - 1} available"):
        serve(same_tick, steps=horizon)
    with pytest.raises(ValueError, match="Cannot execute 1 actions .* 0 available with chunk"):
        serve(same_tick, steps=1, length=1)
    # The policy's own queue keeps every label, whatever the source.
    server, metadata = serve(same_tick, steps=horizon, inference="select_action")
    assert (metadata["chunk_size"], metadata["n_action_steps"]) == (horizon, horizon)
    request = {"task": "wave", "observation.state": state}
    served = [server.infer(request)["actions"] for _ in range(horizon + 1)]
    np.testing.assert_allclose(np.concatenate(served)[:, 6], 0.01 * (np.arange(horizon + 1) % horizon), atol=1e-6)


def test_model_policy_hands_on_new_chunks_once_and_holds_when_inference_stops(tmp_path):
    """Each chunk becomes one action stamped with its observation, clipped to the limits; an older one is dropped;
    when no new chunk arrives the arm holds."""
    from scripts.bench.run_policy import mock_observation
    from src.policy.model import PROTOCOL, ModelPolicy
    from src.robot.arm import MockArm
    from src.robot.servo import Servo

    now = [100.0]
    clock = lambda: now[0]  # noqa: E731
    rows = []
    arm = MockArm(np.zeros(6) + [0, 1.0, -1.0, 1.2, 0, 0], 0.05, lag_s=0.02, clock=clock)
    servo = Servo(arm, rows.append, source="policy", clock=clock, sleep=lambda seconds: None)
    servo.start()

    class FakeModel:
        metadata = {"protocol": PROTOCOL, "action_contract": "absolute_joint_jaw_m", "inference": "chunk", "fps": 10}

        def infer(self, observation):
            assert observation["task"] == "fist" and observation["observation.state"].shape == (7,)
            # The simulated arm has no cameras: black views of the recorded sizes.
            assert {key: value.shape for key, value in observation.items() if "images" in key} == {
                "observation.images.fixed": (400, 640, 3), "observation.images.alternate": (400, 640, 3),
                "observation.images.wrist": (480, 640, 3)}
            start = observation["observation.state"][:6].astype(float)
            return np.array([[*(start + 0.02 * (index + 1) * np.ones(6)), 0.02] for index in range(5)])

    limits = (servo.joint_limits, servo.gripper_max_m)
    for wrong in ({"action_contract": "native_delta"}, {"protocol": "another"}, {"inference": "queue"}):
        with pytest.raises(ValueError, match="must speak piperx-infra-policy"):
            ModelPolicy(SimpleNamespace(metadata={**FakeModel.metadata, **wrong}), mock_observation, "fist", *limits)
    for key, value in (("fps", 0), ("fps", float("nan")), ("n_action_steps", -1), ("n_action_steps", 1.5)):
        with pytest.raises(ValueError, match=key):
            ModelPolicy(SimpleNamespace(metadata={**FakeModel.metadata, key: value}), mock_observation, "fist", *limits)
    single = ModelPolicy(SimpleNamespace(metadata={**FakeModel.metadata, "inference": "select_action"}),
                         mock_observation, "fist", *limits)
    assert single.execute_steps == 1
    single.model.infer = FakeModel().infer
    assert len(single.predict(servo.step()).joints_rad) == 1
    from scripts.bench.run_policy import run

    with pytest.raises(ValueError, match="whole chunks"):
        run(single, SimpleNamespace(move_joints=lambda *args: pytest.fail("unexpected motion")), np.zeros(6), None)
    with pytest.raises(ValueError, match="whole chunks"):
        single.act({}, now[0])
    policy = ModelPolicy(FakeModel(), mock_observation, "fist", *limits)
    assert policy.action_period_s == pytest.approx(0.1) and policy.period_s == servo.period_s

    state = servo.step()
    first = state["t_s"]
    chunk = policy.act(state, first)
    assert policy.next_s == pytest.approx(first + 0.5)  # All five run before the next observation.
    assert policy.act(state, first) is None
    servo.set_action(chunk)
    assert chunk.start_s + chunk.period_s == pytest.approx(first + 0.1) and len(chunk.joints_rad) - 1 == 5
    np.testing.assert_allclose(chunk.at(first + 0.05).joints_rad, (chunk.joints_rad[0] + chunk.joints_rad[1]) / 2)
    assert chunk.at(first + 0.05).gripper_m == pytest.approx((state["command_gripper_m"] + 0.02) / 2)
    start = len(rows)
    for _ in range(round(1.0 / servo.period_s)):  # 1.0 s: the 0.5 s chunk, the hold after it, then silence.
        now[0] += servo.period_s
        row = servo.step()
        if row["t_s"] < policy.next_s:
            assert policy.act(row, now[0]) is None
    followed = rows[start:]
    assert all(row["source"] == "policy" for row in followed)
    assert followed[0]["hold"] is None and followed[-1]["hold"] == "expired target"
    assert followed[-1]["command_gripper_m"] < 0.05
    moved = np.array(followed[-1]["command_rad"]) - np.array(followed[0]["command_rad"])
    assert np.all(moved > 0.05) and np.all(moved < 0.11)
    speeds = np.abs(np.diff([row["command_rad"] for row in followed], axis=0)) / servo.period_s
    assert speeds.max() <= servo.max_speed + 1e-9
    assert policy.act(dict(state, t_s=first - 1.0), now[0]) is None
    assert policy.chunks == 1
    assert policy.act(rows[-1], now[0]) is not None
    # A checkpoint that runs two actions per prediction: only they reach the arm, and the next prediction is due
    # with the second, not when the reply comes.
    two = FakeModel()
    two.metadata = {**FakeModel.metadata, "n_action_steps": 2}
    paced = ModelPolicy(two, mock_observation, "fist", *limits)
    executed = paced.act(rows[-1], now[0])
    assert paced.next_s == pytest.approx(rows[-1]["t_s"] + 0.2)
    assert paced.act(rows[-1], paced.next_s + 1.0) is None  # A late caller still needs a new row.
    assert paced.act(dict(rows[-1], t_s=paced.next_s), paced.next_s) is not None
    assert len(executed.joints_rad) - 1 == len(executed.gripper_m) - 1 == 2 and len(paced.raw) == 5
    # A regressed jaw value half a millimetre below zero ended the run: the arm refuses it. It is clipped.
    from src.robot.arm import check_action

    low = SimpleNamespace(metadata=FakeModel.metadata, infer=lambda observation: np.full((2, 7), -0.0005))
    clipped = ModelPolicy(low, mock_observation, "fist", *limits)
    action = clipped.predict(rows[-1])
    check_action(action, *limits)
    assert action.gripper_m.tolist() == [0.0, 0.0] and clipped.raw[0, 6] == -0.0005


def test_a_neutral_checkpoint_is_given_its_one_instruction_whatever_the_request_says():
    import torch

    seen = []

    class Model:
        def predict_action_chunk(self, batch):
            seen.append(batch["task"])
            return torch.zeros(1, 4, 7)

    request = {"task": "Hand the tissue to the person.", "observation.state": np.zeros(7, np.float32)}
    LeRobotPolicy(Model(), lambda batch: batch, lambda actions: actions, "chunk").infer(request)
    LeRobotPolicy(Model(), lambda batch: batch, lambda actions: actions, "chunk",
                  "Respond appropriately.").infer(request)
    assert seen == [["Hand the tissue to the person."], ["Respond appropriately."]]


# ---- Fine-tuning recipes (config/bench.yaml, bench), without starting LeRobot's trainer. ----


def _training_set(root, fps=10, names=None, views=("fixed", "alternate", "wrist"), frames=5):
    """Write the metadata of a training set in the recorded layout: two episodes of `frames` frames."""
    from src.utils.dataset import TRAINING_SCHEMA, VALUE_NAMES, features

    root = root / "train"
    layout = features({view: (400, 640) for view in views})
    layout["action"] = {**layout["action"], "names": names or VALUE_NAMES}
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(
        {"fps": fps, "features": layout, "total_frames": 2 * frames, "total_episodes": 2, "robot_type": "piper_x"}))
    train = [dict(episode=i, source_episode=i, frames=frames) for i in range(2)]
    (root.parent / "manifest.json").write_text(json.dumps(dict(
        schema=TRAINING_SCHEMA, fps=fps, robot_type="piper_x", source="recording", action_source="servo_command",
        splits=dict(train=train, test=[]))))
    return root


def test_the_update_budget_becomes_micro_steps_with_aligned_warmup_and_two_saves():
    """Accumulation fills the global batch; warmup, decay and saves count micro-steps, LeRobot's step unit."""
    from bench.recipe import MODELS, schedule
    from src.utils.config import load

    config = load("bench")
    budget, run = config["budget"], config["run"]
    for name in MODELS:
        plan = schedule(config, name)
        assert plan["accumulation"] * config[name]["micro_batch"] * run["gpus"] == budget["global_batch"]
        assert plan["optimizer_updates"] == budget["updates"]
        assert plan["micro_steps"] == budget["updates"] * plan["accumulation"]
        assert plan["frames"] == budget["updates"] * budget["global_batch"]
        assert plan["warmup_micro_steps"] % plan["accumulation"] == 0
        assert plan["save_every"] % plan["accumulation"] == 0
        saves = [step for step in range(1, plan["micro_steps"] + 1)
                 if step % plan["save_every"] == 0 or step == plan["micro_steps"]]
        assert len(saves) == run["checkpoints"]
        assert schedule(config, name, 200, smoke=True)["save_every"] == 0
        assert schedule(config, name, smoke=True)["micro_steps"] == 200
        with pytest.raises(ValueError, match="multiple of gradient accumulation"):
            schedule(config, name, plan["accumulation"] + 1)
        with pytest.raises(ValueError, match="multiple of micro_batch"):
            schedule({**config, name: {**config[name], "micro_batch": 3}}, name)


def test_the_learning_rate_reaches_each_models_floor_at_the_final_micro_step():
    """LeRobot's own schedulers reach the requested floor at the end of the budget."""
    import torch
    from lerobot.policies.lawam.configuration_lawam import LaWAMConfig
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    from bench.recipe import schedule
    from src.utils.config import load

    config = load("bench")
    for name, policy_type in (("pi05", PI05Config), ("lawam", LaWAMConfig)):
        model, plan = config[name], schedule(config, name)
        policy = policy_type(device="cpu", optimizer_lr=model["learning_rate"],
                             scheduler_decay_lr=model["final_learning_rate"],
                             scheduler_warmup_steps=plan["warmup_micro_steps"],
                             scheduler_decay_steps=plan["micro_steps"])
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=model["learning_rate"])
        scheduler = policy.get_scheduler_preset().build(optimizer, plan["micro_steps"])
        factor = scheduler.lr_lambdas[0]
        assert factor(plan["micro_steps"]) * model["learning_rate"] == pytest.approx(model["final_learning_rate"])
        assert factor(plan["micro_steps"] - 1) > factor(plan["micro_steps"])


def test_the_lawam_command_assigns_every_view_and_uses_the_recipe(tmp_path):
    """Every recorded view has a role, the first primary view is the predicted one, and the recipe's
    normalization, precision, optimizer and sharding reach LeRobot."""
    from bench.recipe import TRAINER, command, schedule
    from src.utils.config import load

    config = load("bench")
    flags = command("lawam", tmp_path / "set/train", tmp_path / "base", tmp_path / "run", config)
    plan = schedule(config, "lawam")
    assert flags[-1 - flags[::-1].index("-m") + 1] == TRAINER and "--main_process_port=0" in flags
    assert '--policy.primary_image_features=["observation.images.fixed", "observation.images.alternate"]' in flags
    assert '--policy.wrist_image_features=["observation.images.wrist"]' in flags
    assert "--policy.base_vlm=weights/qwen3_vl" in flags
    assert "--policy.lam_image_feature=observation.images.fixed" in flags
    assert '--policy.normalization_mapping={"VISUAL": "IDENTITY", "STATE": "QUANTILES", "ACTION": "QUANTILES"}' in flags
    assert f"--steps={plan['micro_steps']}" in flags and f"--policy.scheduler_decay_steps={plan['micro_steps']}" in flags
    assert "--accelerator.mixed_precision=bf16" in flags and "--policy.optimizer_lr=0.0001" in flags
    assert "--policy.flow_use_state=true" in flags and "--parallelism.dp_shard=2" in flags
    assert any(flag.startswith("--accelerator.fsdp.ignored_modules=") for flag in flags)
    assert "--policy.pre_snap_gripper_action=false" in flags and "--policy.binarize_gripper_action=false" in flags
    assert "--seed=null" in flags and "--dataset.repo_id=set_train" in flags
    transforms = json.loads(next(flag.split("=", 1)[1] for flag in flags
                                 if flag.startswith("--dataset.image_transforms.tfs=")))
    assert set(transforms) == {"brightness", "contrast", "saturation", "hue", "sharpness"}
    single = command("lawam", tmp_path / "set/train", tmp_path / "base", tmp_path / "run",
                     {**config, "run": {**config["run"], "gpus": 1}})
    assert single[1:3] == ["-m", TRAINER] and "--accelerator.gradient_accumulation.steps=8" in single


def test_the_pi05_command_adapts_the_language_model_and_fully_trains_the_other_modules(tmp_path):
    """LoRA covers the language model's attention and FFN; the listed modules are trained and saved in full."""
    import re

    from bench.recipe import command
    from src.utils.config import load

    config = load("bench")
    flags = command("pi05", tmp_path / "set/train", tmp_path / "base", tmp_path / "run", config,
                    tokenizer=tmp_path / "tokenizer")
    assert "--peft.r=16" in flags and "--peft.lora_alpha=16" in flags
    assert "--policy.use_relative_actions=true" in flags and '--policy.relative_exclude_joints=["gripper"]' in flags
    assert f"--policy.text_tokenizer_name={tmp_path / 'tokenizer'}" in flags
    assert "--policy.chunk_size=10" in flags and "--policy.n_action_steps=4" in flags
    assert not any(flag.startswith("--parallelism.dp_shard=") for flag in flags)
    target = next(flag.split("=", 1)[1] for flag in flags if flag.startswith("--peft.target_modules="))
    assert re.fullmatch(target, "model.paligemma_with_expert.paligemma.model.language_model.layers.0.mlp.up_proj")
    assert not re.fullmatch(target, "model.paligemma_with_expert.gemma_expert.model.layers.0.mlp.up_proj")
    full = json.loads(next(flag.split("=", 1)[1] for flag in flags if flag.startswith("--peft.full_training_modules=")))
    assert set(full) == set(config["pi05"]["full_training_modules"])
    small = command("pi05", tmp_path / "set/train", tmp_path / "base", tmp_path / "run",
                    {**config, "pi05": {**config["pi05"], "micro_batch": 4}}, 200, smoke=True,
                    tokenizer=tmp_path / "tokenizer")
    assert "--batch_size=4" in small and "--accelerator.gradient_accumulation.steps=8" in small
    assert "--save_freq=0" in small


def test_only_a_training_set_in_the_recorded_layout_at_the_recipe_rate_is_admitted(tmp_path):
    from bench.recipe import admit_dataset
    from src.utils.config import load
    from src.utils.dataset import VALUE_NAMES

    data = load("bench")["data"]
    assert admit_dataset(_training_set(tmp_path / "good"), data)["fps"] == 10
    unknown = _training_set(tmp_path / "unknown")
    manifest = unknown.parent / "manifest.json"
    content = json.loads(manifest.read_text())
    del content["action_source"]
    manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="manifest"):
        admit_dataset(unknown, data)
    misplaced = _training_set(tmp_path / "misplaced")
    manifest = misplaced.parent / "manifest.json"
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), robot_type="piper_x_simulated")))
    with pytest.raises(ValueError, match="manifest"):
        admit_dataset(misplaced, data)
    with pytest.raises(ValueError, match="Hz"):
        admit_dataset(_training_set(tmp_path / "fast", fps=30), data)
    with pytest.raises(ValueError, match="expects"):
        admit_dataset(_training_set(tmp_path / "two", views=("fixed", "wrist")), data)
    with pytest.raises(ValueError, match="in this order"):  # The jaw first: seven values, the wrong meaning.
        admit_dataset(_training_set(tmp_path / "jawfirst", names=[VALUE_NAMES[-1], *VALUE_NAMES[:-1]]), data)
    with pytest.raises(ValueError, match="lack"):
        admit_dataset(tmp_path / "good/train", {**data, "absolute_action_names": ["jaw"]})
    split = _training_set(tmp_path / "held")
    split.rename(split.parent / "test")
    with pytest.raises(ValueError, match="train split"):
        admit_dataset(split.parent / "test", data)


def test_sample_starts_keep_motion_and_the_time_before_it_without_crossing_episodes():
    """Keep the transition and its lead-in, then thin each remaining stationary run on its own."""
    from bench.sampling import selected_starts

    states = np.zeros((40, 7), dtype=np.float32)
    states[10:20, 0] = 1
    episodes = np.repeat([0, 1], 20)
    options = dict(joint_motion_rad=.0001, jaw_motion_m=.00005, before_motion_seconds=2, stationary_stride=5)
    selected, report = selected_starts(states, episodes, 2, options)
    assert selected.tolist() == [0, 5, 6, 7, 8, 9, 10, 11, 16, 20, 25, 30, 35]
    assert report["motion_frames"] == 2 and report["lead_in_frames"] == 4


def test_sample_starts_drive_lerobots_resumable_sampler_and_refuse_another_training_set(tmp_path):
    """Only the selected starts are drawn, in the same order after a resume as in the unbroken epoch."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets.sampler import EpisodeAwareSampler

    from bench.sampling import build, install_sampler
    from src.utils.config import load

    root = _training_set(tmp_path)
    (root / "data").mkdir()

    def write(states):
        table = pa.table({"index": range(10), "episode_index": np.repeat([0, 1], 5),
                          "observation.state": pa.array(states.tolist(), type=pa.list_(pa.float32(), 7))})
        pq.write_table(table, root / "data/frames.parquet")

    state = np.zeros((10, 7), dtype=np.float32)
    state[[0, 5], 0] = 1
    write(state)
    index_path = tmp_path / "selected.npz"
    build(root, index_path, load("bench")["data"]["sampling"])
    trainer = SimpleNamespace(EpisodeAwareSampler=EpisodeAwareSampler)
    install_sampler(trainer, root, index_path)
    sampler = trainer.EpisodeAwareSampler([0, 5], [5, 10], shuffle=True, seed=42)
    order = list(sampler)
    assert set(order) == {0, 1, 2, 5, 6, 7} and len(order) == 6
    sampler.load_state_dict({"epoch": 0, "start_index": 3})
    assert list(sampler) == order[3:]
    # Another export with the same metadata: other recorded episodes, named by its manifest.
    manifest = json.loads((root.parent / "manifest.json").read_text())
    manifest["splits"]["train"][0]["source_episode"] = 7
    (root.parent / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="different training dataset"):
        install_sampler(SimpleNamespace(EpisodeAwareSampler=EpisodeAwareSampler), root, index_path)


@pytest.mark.parametrize("model", ["pi05", "lawam"])
@pytest.mark.parametrize("flags", [["--dry-run"], []])
def test_finetune_refuses_inputs_its_trainer_cannot_use_before_a_run_folder_exists(
        tmp_path, monkeypatch, capsys, model, flags):
    """A dry run once accepted a missing base, missing or foreign starts and episodes shorter than one chunk."""
    from bench.recipe import split_digest
    from scripts.bench import finetune
    from src.utils.config import load

    horizon = load("bench")[model]["action_horizon"]
    dataset = _training_set(tmp_path / "set", frames=horizon)  # Exactly one complete chunk per episode.
    short = _training_set(tmp_path / "short", frames=horizon - 1)
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"type": model}))
    for name, owner in (("own", dataset), ("foreign", short)):
        np.savez(tmp_path / f"{name}.npz", indices=np.arange(3), split_sha256=np.array(split_digest(owner)))

    class RunFolder(Exception):
        """The entry accepted its inputs and asked for a run folder."""

    def record_path(directory):
        raise RunFolder

    monkeypatch.setattr(finetune, "record_path", record_path)

    def run(split=dataset, folder=base, starts="own.npz"):
        monkeypatch.setattr("sys.argv", ["finetune", model, str(split), "--base", str(folder),
                                         "--sample-indices", str(tmp_path / starts), *flags])
        finetune.main()

    if flags:
        run()
        assert json.loads(capsys.readouterr().out)["sample_indices"] == str(tmp_path / "own.npz")
    else:
        with pytest.raises(RunFolder):
            run()
    with pytest.raises(FileNotFoundError, match="missing"):
        run(folder=tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="config.json"):
        run(folder=tmp_path / "set")  # A folder, but not a checkpoint.
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"type": {"pi05": "lawam", "lawam": "pi05"}[model]}))
    with pytest.raises(ValueError, match=f"not a {model} checkpoint"):
        run(folder=other)
    with pytest.raises(FileNotFoundError, match="missing.npz"):
        run(starts="missing.npz")
    with pytest.raises(ValueError, match="different training dataset"):
        run(starts="foreign.npz")
    with pytest.raises(ValueError, match=f"complete chunk of {horizon} frames"):
        run(split=short, starts="foreign.npz")


def test_instruction_modes_keep_the_task_text_or_use_the_one_neutral_instruction():
    """The neutral instruction changes only the training batch; the stored task text is untouched."""
    from bench.trainer import install_instruction_mode

    original = {"task": ["scene one", "scene two"], "action": np.zeros((2, 7))}
    scenario = SimpleNamespace(_preprocess_dataset_batch=lambda batch: batch)
    install_instruction_mode(scenario, "scenario", "Respond appropriately.")
    assert scenario._preprocess_dataset_batch(original)["task"] == ["scene one", "scene two"]
    neutral = SimpleNamespace(_preprocess_dataset_batch=lambda batch: batch)
    install_instruction_mode(neutral, "neutral", "Respond appropriately.")
    assert neutral._preprocess_dataset_batch(original)["task"] == ["Respond appropriately."] * 2
    assert original["task"] == ["scene one", "scene two"]


def test_relative_action_statistics_read_the_selected_rows_and_keep_the_jaw_absolute():
    """The bulk column read respects the dataset's row selection; offsets do not cross episodes."""
    from datasets import Dataset
    from lerobot.datasets.compute_stats import compute_relative_action_stats

    from bench.trainer import numeric_statistics_inputs
    from src.utils.dataset import VALUE_NAMES

    states = np.concatenate([np.full((3, 7), value, np.float32) for value in (0., 100., 200.)])
    actions = states + 1
    actions[:, 6] = [-1., 1., -1.] * 3
    episodes = np.repeat([0, 1, 2], 3)
    data = Dataset.from_dict({"action": actions, "observation.state": states, "episode_index": episodes})
    features = {"action": {"shape": [7], "names": VALUE_NAMES}, "observation.state": {"shape": [7]}}
    rows = numeric_statistics_inputs(SimpleNamespace(hf_dataset=data.select(range(3, 9)),
                                                     meta=SimpleNamespace(features=features)))
    np.testing.assert_array_equal(rows["action"], actions[3:])
    statistics = compute_relative_action_stats(rows, features, chunk_size=2, exclude_joints=["gripper"])
    np.testing.assert_array_equal(statistics["min"], [1.] * 6 + [-1.])
    np.testing.assert_array_equal(statistics["max"], [1.] * 6 + [1.])


def test_lawam_relative_actions_round_trip_also_through_saved_processors(tmp_path):
    """Offsets are normalized and turned back into absolute targets, also by processors loaded from disk."""
    import torch
    from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep
    from lerobot.processor.factory import load_pretrained_policy_processors, make_policy_processor_pipelines

    from bench.trainer import add_relative_actions
    from src.utils.dataset import VALUE_NAMES

    features = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
                "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    norm = {"STATE": NormalizationMode.MIN_MAX, "ACTION": NormalizationMode.QUANTILES}
    stats = {"action": {"q01": torch.tensor([-.4] * 6 + [0.]), "q99": torch.tensor([.4] * 6 + [.1])},
             "observation.state": {"min": torch.zeros(7), "max": torch.ones(7)}}
    pre, post = make_policy_processor_pipelines(
        input_steps=[NormalizerProcessorStep(features=features, norm_map=norm, stats=stats)],
        output_steps=[UnnormalizerProcessorStep(features={"action": features["action"]}, norm_map=norm,
                                                stats=stats)])
    add_relative_actions(pre, post, VALUE_NAMES, ["gripper"])
    state = torch.tensor([[.1, 1.2, -1., .5, 0., .2, .05]])
    action = state[:, None, :] + torch.linspace(0., .2, 8)[None, :, None]
    action[..., 6] = .1
    first = pre({"observation.state": state, "action": action})["action"]
    assert torch.allclose(first[0, 0, :6], torch.zeros(6))  # The first offset is zero; the jaw stays absolute.
    assert torch.isclose(first[0, 0, 6], torch.tensor(1.))
    assert torch.allclose(post(first), action, atol=1e-6)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    loaded_pre, loaded_post = load_pretrained_policy_processors(tmp_path)
    loaded = loaded_pre({"observation.state": state, "action": action})["action"]
    assert torch.allclose(loaded_post(loaded), action, atol=1e-6)


@pytest.mark.parametrize("failure", ["CUDA error: an illegal memory access was encountered", "Signal 11 (SIGSEGV)"])
def test_a_known_transient_crash_restarts_once_per_saved_step_and_keeps_every_log(tmp_path, monkeypatch, failure):
    """The restart is a new process from the last save; a second crash without new progress ends the run."""
    from bench import recipe, run

    output = tmp_path / "run_folder"
    checkpoint = output / "run/checkpoints/000400"
    commands, environments = [], []

    def process(command, *, stdout, env, **kwargs):
        """Fail after saving one checkpoint on the first attempt."""
        commands.append(command)
        environments.append(env)
        if len(commands) == 1:
            (checkpoint / "training_state").mkdir(parents=True)
            (checkpoint / "training_state/training_step.json").write_text('{"step": 400}')
            (checkpoint.parent / "last").symlink_to(checkpoint.name)
        stdout.write(failure)
        return SimpleNamespace(returncode=1)

    output.mkdir()
    monkeypatch.setattr(run.subprocess, "run", process)
    record = dict(model="lawam", command=["python", "-m", "entry", "--steps=800"], microiterations=800, gpus=1,
                  sample_indices="/starts.npz", instruction_mode="neutral", weights_only=False, policy_contract={})
    with pytest.raises(RuntimeError, match="without new progress"):
        run.train(output, record)
    assert commands == [record["command"], [*recipe.launcher(1),
                        f"--config_path={checkpoint / 'pretrained_model/train_config.json'}", "--resume=true"]]
    assert [entry["resume_step"] for entry in record["attempts"]] == [0, 400]
    assert [entry["returncode"] for entry in record["attempts"]] == [1, 1]
    assert (output / "train.log").read_text() == failure and (output / "train_attempt_2.log").read_text() == failure
    assert json.loads((output / "provenance.json").read_text())["attempts"] == record["attempts"]
    environment = environments[0]
    assert environment["PIPERX_INFRA_BENCH_MODEL"] == "lawam"
    assert environment["PIPERX_INFRA_INSTRUCTION_MODE"] == "neutral"
    assert environment["PIPERX_INFRA_TRAIN_INDICES"] == "/starts.npz"
    assert "PIPERX_INFRA_SMOKE_WEIGHTS_ONLY" not in environment


@pytest.mark.parametrize("difference", ["recorded episode", "action source"])
def test_a_fine_tune_records_which_of_two_equally_large_exports_it_trained_on(tmp_path, monkeypatch, difference):
    """Exports of the same size have the same info.json; the written provenance still tells them apart."""
    from bench import run
    from bench.recipe import admit_dataset, split_digest
    from src.utils.config import load

    config = load("bench")
    horizon = config["lawam"]["action_horizon"]

    def process(command, **kwargs):
        """Leave the final checkpoint a completed training process would."""
        flags = dict(flag.split("=", 1) for flag in command if flag.startswith("--") and "=" in flag)
        checkpoint = Path(flags["--output_dir"]) / "checkpoints" / flags["--steps"]
        (checkpoint / "training_state").mkdir(parents=True)
        (checkpoint / "training_state/training_step.json").write_text(json.dumps({"step": int(flags["--steps"])}))
        (checkpoint.parent / "last").symlink_to(checkpoint.name)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run.subprocess, "run", process)
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"type": "lawam"}')
    datasets = [_training_set(tmp_path / name, frames=horizon) for name in ("first", "second")]
    manifest_path = datasets[1].parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if difference == "recorded episode":
        manifest["splits"]["train"][0]["source_episode"] = 7
    else:
        manifest["action_source"] = "policy_target"
    manifest_path.write_text(json.dumps(manifest))
    assert len({(dataset / "meta/info.json").read_bytes() for dataset in datasets}) == 1

    records = []
    for dataset in datasets:
        output = tmp_path / f"run_{dataset.parent.name}"
        output.mkdir()
        run.finetune("lawam", dataset, admit_dataset(dataset, config["data"], horizon), base, output, config)
        records.append(json.loads((output / "provenance.json").read_text()))
    # The digest is the one the sample starts carry, so a run and its starts can be matched.
    assert [record.get("split_sha256") for record in records] == [split_digest(dataset) for dataset in datasets]
    assert records[0]["split_sha256"] != records[1]["split_sha256"]
    assert [record["policy_contract"]["action_source"] for record in records] == [
        "servo_command", manifest["action_source"]]


def test_every_saved_checkpoint_declares_what_the_policy_layer_needs_to_run_it(tmp_path):
    """The contract of a fine-tune, with the server's protocol name, is accepted by the policy on the servo."""
    from scripts.bench.run_policy import mock_observation
    from bench import recipe
    from bench.trainer import install_checkpoint_contract
    from src.policy.model import PROTOCOL, ModelPolicy
    from src.utils.config import load
    from src.utils.paths import POLICY_CONTRACT

    config = load("bench")
    dataset = _training_set(tmp_path / "set")
    info = recipe.admit_dataset(dataset, config["data"])
    checkpoints = []

    def publish(path):
        assert (path / "pretrained_model" / POLICY_CONTRACT).is_file()
        checkpoints.append(path / "pretrained_model")

    trainer = SimpleNamespace(update_last_checkpoint=publish)
    install_checkpoint_contract(trainer, recipe.contract(config, info, dataset, "neutral"))
    for step in ("008000", "016000"):
        path = tmp_path / "out/run/checkpoints" / step
        (path / "pretrained_model").mkdir(parents=True)
        trainer.update_last_checkpoint(path)
    assert [path.parent.name for path in checkpoints] == ["008000", "016000"]
    contract = json.loads((checkpoints[0] / POLICY_CONTRACT).read_text())
    assert contract["instruction_mode"] == "neutral" and contract["neutral_instruction"] == "Respond appropriately."
    assert contract["views"] == sorted(f"observation.images.{view}" for view in ("fixed", "alternate", "wrist"))
    served = SimpleNamespace(metadata={**contract, "protocol": PROTOCOL, "n_action_steps": 4})
    policy = ModelPolicy(served, mock_observation, "task", np.zeros((6, 2)), 0.1)
    assert policy.action_period_s == pytest.approx(1 / config["data"]["fps"]) and policy.execute_steps == 4


def test_failed_inference_ends_follow_and_reaches_the_caller():
    """An error from the served model terminates the control loop without another prediction."""
    import threading
    from scripts.bench.run_policy import run

    def fail(state, now_s):
        raise RuntimeError("model failed")

    arm = SimpleNamespace(row={}, move_joints=lambda *args: None, require_running=lambda: None)
    policy = SimpleNamespace(require_chunk=lambda: None, period_s=0.005, act=fail)
    leave = threading.Event()
    with pytest.raises(RuntimeError, match="model failed"):
        run(policy, arm, np.zeros(6), leave)
    assert leave.is_set()


def test_rendered_policy_closes_the_loop_through_the_simulated_arm():
    """A local model receives synchronized RGB and feedback, and its chunk changes the next observation."""
    import functools
    import threading
    from contextlib import closing

    from scripts.bench.run_policy import observations, run
    from src.policy.model import ModelPolicy, PROTOCOL
    from src.robot.arm import MockArm
    from src.robot.control import ControlSpec
    from src.robot.ik import Chain
    from src.robot.motion import ArmMotion
    from src.robot.planner import Planner
    from src.utils.config import load
    from src.utils.dataset import ACTION_CONTRACT, view_shapes

    snapshots = []
    leave = threading.Event()
    ready = np.deg2rad(load("policy")["ready_joints_deg"])
    goal = ready + [0.16, 0, 0, 0, 0, 0]

    def predict(obs):
        snapshots.append(obs)
        if len(snapshots) == 3:
            leave.set()
        return np.tile([*goal, 0.02], (4, 1))

    metadata = dict(protocol=PROTOCOL, inference="chunk", fps=10, action_contract=ACTION_CONTRACT)
    model = SimpleNamespace(metadata=metadata, infer=predict)
    spec = ControlSpec(functools.partial(MockArm, ready - [0, 0.04, 0, 0, 0, 0], 0.05), "policy", None, True)
    arm = ArmMotion(spec, Planner(Chain.station()))
    arm.start()
    with closing(arm), observations("mujoco") as observe:
        policy = ModelPolicy(model, observe, "test", arm.joint_limits, arm.gripper_max_m)
        run(policy, arm, ready, leave)
    first, _, last = snapshots
    assert last["task"] == "test" and last["observation.state"][0] > first["observation.state"][0] + 0.1
    for view, (_, size) in view_shapes().items():
        key = f"observation.images.{view}"
        assert first[key].shape == (*size, 3) and first[key].dtype == np.uint8
        assert first[key].std() > 0 and not np.array_equal(first[key], last[key])


def test_server_keeps_one_episode_while_another_client_connects(monkeypatch):
    """A second connection cannot reset the processor's relative action anchor during inference."""
    import asyncio
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock
    import websockets.asyncio.server
    import websockets.exceptions
    from openpi_client import msgpack_numpy
    from bench.server import serve

    reset, predictions = [], []
    policy = SimpleNamespace(reset=lambda: reset.append(True), infer=predictions.append)

    @asynccontextmanager
    async def listener(handler, *args, **kwargs):
        # No client can observe a cold model or inherit the warm-up episode.
        from src.utils.dataset import view_shapes

        warmup, = predictions
        assert warmup["task"] and warmup["observation.state"].shape == (7,) and not reset
        for view, (_, size) in view_shapes().items():
            image = warmup["observation.images." + view]
            assert image.shape == (*size, 3) and image.dtype == np.uint8

        async def exercise():
            entered, release = asyncio.Event(), asyncio.Event()

            async def request():
                entered.set()
                await release.wait()
                raise websockets.exceptions.ConnectionClosedOK(None, None)

            first = asyncio.create_task(handler(SimpleNamespace(send=AsyncMock(), recv=request)))
            await asyncio.wait_for(entered.wait(), timeout=2)
            other = SimpleNamespace(close=AsyncMock())
            await handler(other)
            assert other.close.await_args.kwargs["code"] == 1013 and len(reset) == 1
            release.set()
            await first
            send = AsyncMock()
            await handler(SimpleNamespace(send=send, recv=request))
            assert len(reset) == 2 and msgpack_numpy.unpackb(send.await_args.args[0]) == {"fps": 10}

        yield SimpleNamespace(serve_forever=exercise)

    monkeypatch.setattr(websockets.asyncio.server, "serve", listener)
    serve(policy, {"fps": 10}, 0)


def test_policy_stops_on_fault_and_rejects_nonfinite_local_predictions():
    from src.policy.model import PROTOCOL, ModelPolicy
    from src.robot.arm import ActionRejected
    from src.utils.dataset import ACTION_CONTRACT

    metadata = dict(protocol=PROTOCOL, inference="chunk", fps=10, action_contract=ACTION_CONTRACT)
    calls = []
    model = SimpleNamespace(metadata=metadata, infer=lambda request: calls.append(request) or np.full((1, 7), np.inf))
    policy = ModelPolicy(model, lambda row: {}, "test", np.tile([-1, 1], (6, 1)), 0.1)
    with pytest.raises(ActionRejected, match="tracking"):
        policy.act(dict(t_s=1, fault="tracking"), 1)
    assert not calls
    with pytest.raises(ValueError, match="finite"):
        policy.act(dict(t_s=2), 2)


def test_station_policy_checks_inputs_before_opening_arm_and_skips_ready_motion(monkeypatch):
    import sys
    import time

    from scripts.bench import run_policy
    from src.camera.cameras import StaleObservation
    from src.policy.model import PROTOCOL
    from src.utils.dataset import ACTION_CONTRACT, view_shapes

    metadata = dict(protocol=PROTOCOL, inference="chunk", fps=10, action_contract=ACTION_CONTRACT,
                    views=[f"observation.images.{key}" for key in view_shapes()], robot_type="piper_x",
                    action_source="servo_command")
    opened = []
    client = SimpleNamespace(metadata=metadata, close=lambda: None)
    monkeypatch.setattr(run_policy, "PolicyClient", lambda *args: client)
    delay = 1.0

    def reader(shape):
        return lambda: (np.zeros((*shape, 3), np.uint8), time.monotonic() - delay)

    monkeypatch.setattr(run_policy, "cache_readers", lambda: {k: reader(s) for k, (s, _) in view_shapes().items()})
    arm = SimpleNamespace(close=lambda: None, row={"fault": "test fault"}, require_running=lambda: None)
    monkeypatch.setattr(run_policy, "open_arm", lambda *args: opened.append(args[:2]) or arm)
    args = ["run_policy", "--arm", "real", "--task", "test"]
    for options in (["--images", "cameras"], ["--confirm-clear"], ["--confirm-clear", "--images", "mujoco"]):
        monkeypatch.setattr(sys, "argv", args + options)
        with pytest.raises(SystemExit):
            run_policy.main()
    monkeypatch.setattr(sys, "argv", args + ["--images", "cameras", "--confirm-clear"])
    with pytest.raises(StaleObservation):
        run_policy.main()
    delay = 0.0
    for key, value in (("robot_type", "piper_x_simulated"), ("action_source", None), ("inference", "select_action")):
        with monkeypatch.context() as trial:
            trial.setitem(metadata, key, value)
            with pytest.raises(ValueError):
                run_policy.main()
    assert not opened
    from src.robot.arm import ActionRejected

    with pytest.raises(ActionRejected, match="test fault"):
        run_policy.main()
    assert opened == [("policy", "real")]

    # With a healthy row, the first observation must use the measured pose. No move_joints exists on this arm.
    arm.row = dict(fault=None, measured_rad=np.array([0, 1, -1, 0, 0, 0]), measured_gripper_m=0.03,
                   command_rad=[0.01, 1, -1, 0, 0, 0], command_gripper_m=0.04,
                   t_s=time.monotonic(), feedback_stamp_s=time.monotonic())

    def infer(observation):
        np.testing.assert_allclose(observation["observation.state"], [0, 1, -1, 0, 0, 0, 0.03])
        assert all(view in observation for view in metadata["views"])
        return np.tile(observation["observation.state"], (4, 1))

    def accept(action):
        assert action.source == "policy"
        np.testing.assert_allclose(action.joints_rad[0], arm.row["command_rad"])
        np.testing.assert_allclose(action.joints_rad[1:], np.tile(arm.row["measured_rad"], (4, 1)))
        assert action.gripper_m[0] == arm.row["command_gripper_m"]
        arm.row["fault"] = "done"

    client.infer = infer
    arm.act = accept
    with pytest.raises(ActionRejected, match="done"):
        run_policy.main()
    assert opened == [("policy", "real")] * 2


def test_pi05_missing_base_does_not_return_a_random_policy(tmp_path, monkeypatch):
    """A moved or broken base must fail before a LoRA adapter can be served."""
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    monkeypatch.setattr(PI05Policy, "__init__", lambda self, config: None)
    with pytest.raises(OSError, match="model.safetensors"):
        PI05Policy.from_pretrained(tmp_path, config=object())


def test_late_prediction_cannot_start_motion_in_the_hold_interval(monkeypatch):
    from src.policy import model
    from src.utils.dataset import ACTION_CONTRACT

    clock = iter((0.0, 0.51, 0.52, 0.64))
    monkeypatch.setattr(model, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    metadata = dict(protocol=model.PROTOCOL, inference="chunk", action_contract=ACTION_CONTRACT,
                    fps=10, n_action_steps=4)
    client = SimpleNamespace(metadata=metadata, infer=lambda request: np.zeros((10, 7)))
    policy = model.ModelPolicy(client, lambda row: {}, "test", np.tile([-1, 1], (6, 1)), 0.1)
    assert policy.act(dict(t_s=0), 0) is None
    chunk = policy.act(dict(t_s=0.52, command_rad=np.zeros(6), command_gripper_m=0.04), 0.52)
    assert chunk.start_s + chunk.period_s == pytest.approx(0.62)
