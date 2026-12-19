"""A served model as a policy: observations in, one `src.robot.arm.Action` per prediction out.

Input: a policy server that speaks `PROTOCOL` and a function that turns the servo's latest row into the
model's observation. An observation has the names of the recorded dataset (data_collection):

    observation.images.<view>   one RGB picture per view of config/recording.yaml, uint8 height x width x 3
    observation.state           six measured joint angles, rad, and the measured jaw opening, m, float32
    task                        the instruction text, added here

The metadata the server sends on connection is the checkpoint contract: `protocol`, `action_contract`,
`inference`, `fps`, and for chunk servers `n_action_steps`. Output: `Action`s of `absolute_joint_jaw_m`
waypoints (six joint radians and a jaw opening in metres), one action period apart, the first due one period
after the observation. A `chunk` server returns its whole chunk and `n_action_steps` says how many of its
actions run before the next prediction (without it they all run); a `select_action` server returns one action
per request. Only those actions are handed to the arm. A program that runs in real time predicts alongside control
and waits for the time `infer_once` returns, when the last of them is due (`act`: chunk servers only). Times are
seconds on the clock of the servo rows.
"""

import threading
import time
import urllib.request
from typing import Callable, Protocol

import numpy as np

from src.robot.arm import Action
from src.utils.config import load
from src.utils.dataset import ACTION_CONTRACT

# What a server must declare for its model to control the arm.
PROTOCOL = "socialarm-policy"
INFERENCE_MODES = ("chunk", "select_action")


class Model(Protocol):
    """A policy client: the server metadata with the checkpoint contract, and the actions of one observation."""

    metadata: dict

    def infer(self, observation: dict) -> np.ndarray:
        """Return actions of shape (horizon, 7)."""
        ...


class PolicyClient:
    """One connection to a policy server; a connection is one episode of the served model."""

    def __init__(self, host: str = "127.0.0.1", port: int | None = None, *, sampling_seed: int | None = None):
        """Connect after a health check; `sampling_seed` fixes the noise of every prediction of this episode."""
        from openpi_client.websocket_client_policy import WebsocketClientPolicy

        if port is None:
            port = load("ports")["policy_server"]
        self.random = np.random.default_rng(sampling_seed) if sampling_seed is not None else None
        # Fail clearly before the client's unbounded connection wait.
        with urllib.request.urlopen(f"http://{host}:{port}/healthz", timeout=5):
            pass
        self.client = WebsocketClientPolicy(host=host, port=port)
        self.metadata = self.client.get_server_metadata()

    def infer(self, observation: dict) -> np.ndarray:
        """Return the finite nonempty (horizon, 7) actions of one observation."""
        inputs = dict(observation)
        if self.random is not None:
            inputs["sampling_seed"] = int(self.random.integers(np.iinfo(np.int64).max))
        actions = np.asarray(self.client.infer(inputs)["actions"], dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError("The server must return a nonempty finite (horizon, 7) action array")
        return actions

    def close(self):
        """Close the socket of the upstream client."""
        self.client._ws.close()


class ModelPolicy:
    """Let one served model control the arm; a `src.robot.arm.Policy`."""

    def __init__(self, model: Model, observe: Callable[[dict], dict], task: str, joint_limits: np.ndarray,
                 gripper_max_m: float):
        """`observe(state)` turns the servo's latest row into the model's views and state; `task` is the
        instruction; the model's actions are clipped to the limits (URDF joint limits in radians, gripper range
        in metres): a regressed jaw opening ends a little below zero."""
        contract = model.metadata
        if (contract.get("protocol") != PROTOCOL or contract.get("action_contract") != ACTION_CONTRACT
                or contract.get("inference") not in INFERENCE_MODES or "fps" not in contract):
            raise ValueError(f"The server must speak {PROTOCOL}: {ACTION_CONTRACT} actions, their fps and an "
                             f"inference mode of {INFERENCE_MODES}")
        if "views" in contract:
            views = sorted(f"observation.images.{view}" for view in load("recording")["images"])
            if sorted(contract["views"]) != views:
                raise ValueError(f"The server expects {contract['views']}, the station supplies {views}")
        self.model, self.observe, self.task = model, observe, task
        self.joint_limits, self.gripper_max_m = joint_limits, gripper_max_m
        self.inference = contract["inference"]
        self.action_period_s = 1 / contract["fps"]
        # Actions of one prediction that run before the next one; None runs them all.
        self.execute_steps = 1 if self.inference == "select_action" else contract.get("n_action_steps")
        self.hold_s = load("policy")["hold_after_chunk_s"]
        self.period_s = 1 / load("robot")["servo"]["rate_hz"]  # A new chunk is handed on within one servo tick.
        self.state: dict | None = None  # The latest servo row, which the next prediction observes.
        self.raw: np.ndarray | None = None  # The model's own actions of the latest prediction, before clipping.
        self.chunks = 0
        self.inference_s = 0.0  # Time spent in predictions, for the mean the program reports.
        self._lock = threading.Lock()
        self._new: Action | None = None
        self._observed_s = -np.inf  # Observation time of the newest chunk.

    def predict(self) -> Action:
        """Send the latest observation to the model; return the actions that run before the next prediction,
        waypoint i due i + 1 periods after the observation."""
        state = self.state
        assert state is not None
        started = time.monotonic()
        self.raw = np.asarray(self.model.infer(dict(self.observe(state), task=self.task)), float)
        self.inference_s += time.monotonic() - started
        actions = self.raw[: self.execute_steps]
        self.chunks += 1
        return Action(np.clip(actions[:, :6], *self.joint_limits.T), np.clip(actions[:, 6], 0.0, self.gripper_max_m),
                      "policy", state["t_s"] + self.action_period_s, self.hold_s + self.action_period_s,
                      period_s=self.action_period_s)

    def require_chunk(self) -> None:
        """Validate the scheduling mode before the first move or a standalone scheduled prediction."""
        if self.inference != "chunk":
            raise ValueError("Scheduled inference needs a server of whole chunks")

    def infer_once(self) -> float:
        """Predict from the latest observation and return when the last action of the reply is due, the time
        of the next prediction; a chunk observed earlier than the current one is dropped."""
        self.require_chunk()
        action = self.predict()
        with self._lock:
            if action.start_s > self._observed_s:
                self._new, self._observed_s = action, action.start_s
        return action.start_s + (len(action.joints_rad) - 1) * self.action_period_s

    def act(self, state: dict, now_s: float) -> Action | None:
        """Return the chunk that arrived since the last call, or None to go on with the current one."""
        self.state = state
        with self._lock:
            action, self._new = self._new, None
        return action
