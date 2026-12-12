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
actions run before the next prediction; a `select_action` server returns one action per request. A program
that runs in real time predicts back to back in a thread (`infer_once`, `act`: chunk servers only); a program
on a simulated clock predicts when the last prediction's actions have run (`predict`, `execute_steps`). Times
are seconds on the clock of the servo rows.
"""

import threading
from typing import Callable, Protocol

import numpy as np

from src.robot.arm import Action
from src.utils.config import load

# What a server must declare for its model to control the arm.
PROTOCOL = "socialarm-policy"
ACTION_CONTRACT = "absolute_joint_jaw_m"
INFERENCE_MODES = ("chunk", "select_action")


class Model(Protocol):
    """A policy client: the server metadata with the checkpoint contract, and the actions of one observation."""

    metadata: dict

    def infer(self, observation: dict) -> np.ndarray:
        """Return actions of shape (horizon, 7)."""
        ...


def state_vector(row: dict) -> np.ndarray:
    """Return `observation.state` of one servo row: six measured joint radians and the jaw opening in metres."""
    return np.array([*row["measured_rad"], row["measured_gripper_m"]], np.float32)


class ModelPolicy:
    """Let one served model control the arm; a `src.robot.arm.Policy`."""

    def __init__(self, model: Model, observe: Callable[[dict], dict], task: str, joint_limits: np.ndarray,
                 gripper_max_m: float):
        """`observe(state)` turns the servo's latest row into the model's views and state; `task` is the
        instruction; the limits (URDF joint limits in radians, gripper range in metres) clip the actions."""
        contract = model.metadata
        if (contract.get("protocol") != PROTOCOL or contract.get("action_contract") != ACTION_CONTRACT
                or contract.get("inference") not in INFERENCE_MODES or "fps" not in contract):
            raise ValueError(f"The server must speak {PROTOCOL}: {ACTION_CONTRACT} actions, their fps and an "
                             f"inference mode of {INFERENCE_MODES}")
        self.model, self.observe, self.task = model, observe, task
        self.joint_limits, self.gripper_max_m = joint_limits, gripper_max_m
        self.inference = contract["inference"]
        self.action_period_s = 1 / contract["fps"]
        # Actions of one prediction that run before the next one on a simulated clock; None runs them all.
        self.execute_steps = 1 if self.inference == "select_action" else contract.get("n_action_steps")
        self.hold_s = load("policy")["hold_after_chunk_s"]
        self.period_s = 1 / load("robot")["servo"]["rate_hz"]  # A new chunk is handed on within one servo tick.
        self.state: dict | None = None  # The latest servo row, which the next prediction observes.
        self.raw: np.ndarray | None = None  # The model's own actions of the latest prediction, before clipping.
        self.chunks = 0
        self._lock = threading.Lock()
        self._new: Action | None = None
        self._observed_s = -np.inf  # Observation time of the newest chunk.

    def predict(self) -> Action:
        """Send the latest observation to the model; return its actions, waypoint i due i + 1 periods after it."""
        state = self.state
        assert state is not None
        self.raw = np.asarray(self.model.infer(dict(self.observe(state), task=self.task)), float)
        actions = self.raw[:1] if self.inference == "select_action" else self.raw
        self.chunks += 1
        return Action(np.clip(actions[:, :6], *self.joint_limits.T), np.clip(actions[:, 6], 0.0, self.gripper_max_m),
                      "policy", state["t_s"] + self.action_period_s, self.hold_s + self.action_period_s,
                      period_s=self.action_period_s)

    def infer_once(self) -> None:
        """Predict from the latest observation; a chunk observed earlier than the current one is dropped."""
        if self.inference != "chunk":
            raise ValueError("Back-to-back prediction needs a server of whole chunks")
        action = self.predict()
        with self._lock:
            if action.start_s > self._observed_s:
                self._new, self._observed_s = action, action.start_s

    def act(self, state: dict, now_s: float) -> Action | None:
        """Return the chunk that arrived since the last call, or None to go on with the current one."""
        self.state = state
        with self._lock:
            action, self._new = self._new, None
        return action
