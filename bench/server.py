"""A LeRobot checkpoint as a policy server of `piperx-infra-policy` on localhost (entry: scripts.bench.serve).

Request: the observation of `src.policy.model` (`observation.images.<view>` as uint8 RGB, `observation.state`,
`task`) and an optional nonnegative integer `sampling_seed`. Response: `actions`, the unnormalized
(steps, 7) array of absolute joint radians and jaw metres, plus server timing. A `chunk` server returns the
predicted chunk, without its label 0 when the checkpoint's `action_source` is `servo_command`; in
`select_action` inference the policy keeps its own action queue, as LeRobot's evaluator does, and each request
returns one action. The checkpoint's `policy_contract.json` (written by bench.run) declares the action contract
and source, the action rate, the views and the instruction mode; a checkpoint trained with the neutral
instruction is always given that instruction, whatever the request says. A pi0.5 checkpoint is a LoRA adapter
and is loaded onto the base weights it names. Importing this module loads no model library.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from src.policy.model import INFERENCE_MODES, PROTOCOL
from src.utils.dataset import ACTION_SOURCES, mock_observation
from src.utils.paths import POLICY_CONTRACT


class LeRobotPolicy:
    """Map one observation to one LeRobot policy and return unnormalized actions."""

    def __init__(self, policy, preprocessor, postprocessor, inference: str, instruction: str | None = None,
                 first_label: int = 0):
        """`instruction`, when given, replaces the task text of every request; `first_label` is the index of the
        first predicted action each response returns."""
        self.policy, self.preprocessor, self.postprocessor = policy, preprocessor, postprocessor
        self.inference, self.instruction, self.first_label = inference, instruction, first_label

    def reset(self) -> None:
        """Clear the policy's queued actions at an episode boundary."""
        self.policy.reset()

    def infer(self, request: dict) -> dict:
        """Return {"actions": (steps, 7) float64}, one step in `select_action`; a seed fixes the sampling noise."""
        import torch

        inputs = dict(request)
        seed = inputs.pop("sampling_seed", None)
        if seed is not None and (not isinstance(seed, int) or seed < 0):
            raise ValueError("Sampling seed must be a nonnegative integer")
        task = str(inputs.pop("task"))
        batch: dict = {"task": [task if self.instruction is None else self.instruction]}
        for key, value in inputs.items():
            array = torch.from_numpy(np.array(value, copy=True, order="C"))
            # Pictures arrive height x width x 3 in 0..255; LeRobot reads 3 x height x width in 0..1.
            batch[key] = (array.permute(2, 0, 1).float() / 255 if key.startswith("observation.images.")
                          else array.float())[None]
        if seed is not None:
            torch.manual_seed(seed)
        predict = self.policy.select_action if self.inference == "select_action" else self.policy.predict_action_chunk
        with torch.inference_mode():
            actions = self.postprocessor(predict(self.preprocessor(batch)))
        actions = actions.reshape(-1, actions.shape[-1])[self.first_label:]
        return {"actions": actions.float().cpu().numpy().astype(np.float64)}


def load_policy(source: str, device: str, execute_steps: int | None = None,
                inference: str | None = None) -> tuple[LeRobotPolicy, dict]:
    """Load a fine-tuned LeRobot checkpoint and its contract; return the policy and the server metadata.

    execute_steps replaces the trained number of actions run before the next prediction, in `select_action` the
    length of the policy's own queue; inference replaces the contract's inference mode.
    """
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.processor import bind_relative_anchor

    contract = json.loads((Path(source) / POLICY_CONTRACT).read_text())
    if contract.get("action_source") not in ACTION_SOURCES:
        raise ValueError(f"Checkpoint action_source must be one of {ACTION_SOURCES}")
    config = PreTrainedConfig.from_pretrained(source)
    config.device = device
    config.pretrained_path = Path(source)
    if config.type == "pi05":
        # Training may compile; a compilation at the first request takes minutes and outlasts the client.
        config.compile_model = False
    inference = inference or contract["inference"]
    if inference not in INFERENCE_MODES:
        raise ValueError(f"Inference mode {inference} must be one of {INFERENCE_MODES}")
    # The first action of a served chunk is due one period after the observation. Label 0 of a servo command was sent
    # at the observation itself. A policy target can already be the next waypoint.
    first_label = int(inference == "chunk" and contract["action_source"] == "servo_command")
    horizon = (config.action_horizon if config.type == "lawam" else config.chunk_size) - first_label
    if execute_steps is not None:
        config.n_action_steps = execute_steps
    if not 1 <= config.n_action_steps <= horizon:
        raise ValueError(f"Cannot execute {config.n_action_steps} actions per prediction: {horizon} available with "
                         f"{inference} inference, at least 1 required")
    policy_class = get_policy_class(config.type)
    if config.use_peft:
        from peft import PeftConfig, PeftModel

        adapter = PeftConfig.from_pretrained(source)
        policy = policy_class.from_pretrained(adapter.base_model_name_or_path, config=config)
        policy = PeftModel.from_pretrained(policy, source, config=adapter, is_trainable=False)
    else:
        policy = policy_class.from_pretrained(source, config=config)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        config, pretrained_path=source, preprocessor_overrides={"device_processor": {"device": device}})
    # Offsets of a queued chunk stay relative to the joints observed when that chunk was predicted.
    bind_relative_anchor(policy, preprocessor)
    instruction = contract["neutral_instruction"] if contract["instruction_mode"] == "neutral" else None
    return LeRobotPolicy(policy, preprocessor, postprocessor, inference, instruction, first_label), {
        **contract,
        "protocol": PROTOCOL,
        "model": config.type,
        "chunk_size": horizon,
        "n_action_steps": config.n_action_steps,
        "inference": inference,
    }


class ServedPolicy(Protocol):
    """An episode-resettable model behind the server."""

    def reset(self) -> None:
        """Reset one client's episode state."""
        ...

    def infer(self, request: dict) -> dict:
        """Return the model's actions for an observation."""
        ...


def serve(policy: ServedPolicy, metadata: dict, port: int) -> None:
    """Serve one client connection at a time; each connection is one episode with a fresh policy state."""
    import asyncio
    import http
    import traceback

    from openpi_client import msgpack_numpy
    import websockets.asyncio.server as server
    import websockets.frames

    def health(connection, request):
        if request.path == "/healthz":
            return connection.respond(http.HTTPStatus.OK, "OK\n")
        return None

    episode = asyncio.Lock()

    async def handler(websocket):
        # Relative actions reference the joints of this connection. Another reset would replace that anchor.
        if episode.locked():
            await websocket.close(code=websockets.frames.CloseCode.TRY_AGAIN_LATER,
                                  reason="Another episode is connected")
            return
        async with episode:
            await predict(websocket)

    async def predict(websocket):
        packer = msgpack_numpy.Packer()
        policy.reset()
        await websocket.send(packer.pack(metadata))
        while True:
            try:
                request = msgpack_numpy.unpackb(await websocket.recv())
                started = time.monotonic()
                response = await asyncio.to_thread(policy.infer, request)
                response["server_timing"] = {"infer_ms": 1000 * (time.monotonic() - started)}
                await websocket.send(packer.pack(response))
            except websockets.ConnectionClosed:
                break
            except Exception:
                # Report the model error to the client, then close this episode's connection.
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR, reason="Inference failed"
                )
                raise

    async def run():
        # Exercise the inference worker before /healthz opens. Each connection resets the policy.
        sample = mock_observation(dict(measured_rad=np.zeros(6), measured_gripper_m=0.0))
        await asyncio.to_thread(policy.infer, dict(sample, task="Hold position."))
        async with server.serve(
            handler, "127.0.0.1", port, compression=None, max_size=None, process_request=health
        ) as listener:
            await listener.serve_forever()

    asyncio.run(run())
