"""A LeRobot checkpoint as a policy server of `socialarm-policy` on localhost (entry: scripts.bench.serve).

Request: the observation of `src.policy.model` (`observation.images.<view>` as uint8 RGB, `observation.state`,
`task`) and an optional nonnegative integer `sampling_seed`. Response: `actions`, the unnormalized
(horizon, 7) array of absolute joint radians and jaw metres, plus server timing. A `chunk` server returns the
whole predicted chunk; in `select_action` inference the policy keeps its own action queue, as LeRobot's
evaluator does, and each request returns one action. The checkpoint's `policy_contract.json` (written by
bench.run) declares the action contract, the action rate, the views and the instruction mode; a checkpoint
trained with the neutral instruction is always given that instruction, whatever the request says. A pi0.5
checkpoint is a LoRA adapter and is loaded onto the base weights it names. Importing this module loads no
model library.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from src.policy.model import INFERENCE_MODES, PROTOCOL
from src.utils.paths import POLICY_CONTRACT


class LeRobotPolicy:
    """Map one observation to one LeRobot policy and return unnormalized actions."""

    def __init__(self, policy, preprocessor, postprocessor, inference: str, instruction: str | None = None):
        """`instruction`, when given, replaces the task text of every request."""
        self.policy, self.preprocessor, self.postprocessor = policy, preprocessor, postprocessor
        self.inference, self.instruction = inference, instruction

    def reset(self) -> None:
        """Clear the policy's queued actions at an episode boundary."""
        self.policy.reset()

    def infer(self, request: dict) -> dict:
        """Return {"actions": (horizon, 7) float64}; a seed fixes the sampling noise."""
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
        return {"actions": actions.reshape(-1, actions.shape[-1]).float().cpu().numpy().astype(np.float64)}


def load_policy(source: str, device: str, execute_steps: int | None = None,
                inference: str | None = None) -> tuple[LeRobotPolicy, dict]:
    """Load a fine-tuned LeRobot checkpoint and its contract; return the policy and the server metadata.

    execute_steps replaces the trained number of chunk actions run before the next prediction;
    inference replaces the contract's inference mode.
    """
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.processor import bind_relative_anchor

    contract = json.loads((Path(source) / POLICY_CONTRACT).read_text())
    config = PreTrainedConfig.from_pretrained(source)
    config.device = device
    config.pretrained_path = Path(source)
    if config.type == "pi05":
        # Training may compile; a compilation at the first request takes minutes and outlasts the client.
        config.compile_model = False
    horizon = config.action_horizon if config.type == "lawam" else config.chunk_size
    if execute_steps is not None:
        if not 1 <= execute_steps <= horizon:
            raise ValueError(f"Execute 1 to {horizon} actions per prediction")
        config.n_action_steps = execute_steps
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
    inference = inference or contract["inference"]
    if inference not in INFERENCE_MODES:
        raise ValueError(f"Inference mode {inference} must be one of {INFERENCE_MODES}")
    instruction = contract["neutral_instruction"] if contract["instruction_mode"] == "neutral" else None
    return LeRobotPolicy(policy, preprocessor, postprocessor, inference, instruction), {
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
    """Serve one client connection at a time; each connection is one episode with a fresh policy state.

    A second connection is closed at once with "try again later" until the first has ended, its running
    prediction included.
    """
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

    busy = False

    async def handler(websocket):
        nonlocal busy
        if busy:
            # The model and its processors hold one episode's state (queued actions, the joints that predicted
            # offsets are relative to): two interleaved clients each got actions from the other's joints.
            await websocket.close(code=websockets.frames.CloseCode.TRY_AGAIN_LATER,
                                  reason="Another episode is connected")
            return
        busy = True
        try:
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
        finally:
            busy = False

    async def run():
        async with server.serve(
            handler, "127.0.0.1", port, compression=None, max_size=None, process_request=health
        ) as listener:
            await listener.serve_forever()

    asyncio.run(run())
