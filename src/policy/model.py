"""Turn policy predictions into timed joint and gripper waypoints.

The model receives the same fields as a recorded observation plus the task text.

    observation.images.<view>   uint8 RGB, height × width × 3
    observation.state           float32, six measured angles (rad) and jaw opening (m)
    task                        instruction for the current episode

A model returns absolute waypoints in the same units. Its metadata defines the action
contract, inference mode and waypoint rate (Hz). A chunk can schedule its first
``n_action_steps`` or the full prediction. Single-action clients predict one step per call.

Scheduled execution anchors each chunk to the observation's host monotonic timestamp (s).
The servo continues to run while the model predicts.
"""

from dataclasses import replace
import logging
import time
import urllib.request
from typing import Callable, Protocol

import numpy as np

from src.robot.arm import Action, ActionRejected
from src.utils.config import load
from src.utils.dataset import ACTION_CONTRACT

PROTOCOL = "piperx-infra-policy"
INFERENCE_MODES = ("chunk", "select_action")


class Model(Protocol):
    """A policy client: the server metadata with the checkpoint contract, and the actions of one observation."""

    metadata: dict

    def infer(self, observation: dict) -> np.ndarray:
        """Return actions of shape (horizon, 7)."""
        ...


def checked_actions(values) -> np.ndarray:
    """Reject malformed predictions before clipping can turn infinity into a joint limit."""
    actions = np.asarray(values, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
        raise ValueError("The model must return a nonempty finite (horizon, 7) action array")
    return actions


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
        return checked_actions(self.client.infer(inputs)["actions"])

    def close(self):
        """Close the socket of the upstream client."""
        self.client._ws.close()


class ModelPolicy:
    """Schedule model waypoints on the observation clock for the independent servo."""

    def __init__(self, model: Model, observe: Callable[[dict], dict], task: str, joint_limits: np.ndarray,
                 gripper_max_m: float):
        """Build observations from servo rows and attach the episode instruction.

        Regressed jaw widths can fall below zero. Clip absolute predictions to the
        gripper range (m) and URDF joint ranges (rad) before creating an action.
        """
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
        if not 0 < contract["fps"] < np.inf:
            raise ValueError("Policy fps must be finite and positive")
        self.action_period_s = 1 / contract["fps"]
        # An omitted step count schedules the whole chunk.
        self.execute_steps = 1 if self.inference == "select_action" else contract.get("n_action_steps")
        if self.execute_steps is not None and (type(self.execute_steps) is not int or self.execute_steps < 1):
            raise ValueError("n_action_steps must be a positive integer")
        self.hold_s = load("policy")["hold_after_chunk_s"]
        self.period_s = 1 / load("robot")["servo"]["rate_hz"]
        self.next_s: float | None = None
        self.raw: np.ndarray | None = None  # The model's own actions of the latest prediction, before clipping.
        self.chunks = 0
        self.last_inference_s = 0.0
        self.inference_s = 0.0  # Time spent in predictions, for the mean the program reports.

    def predict(self, state: dict) -> Action:
        """Predict once from a servo row, with the first action due one period after observation."""
        started = time.monotonic()
        values = self.model.infer(dict(self.observe(state), task=self.task))
        self.raw = values if isinstance(self.model, PolicyClient) else checked_actions(values)
        self.last_inference_s = time.monotonic() - started
        self.inference_s += self.last_inference_s
        actions = self.raw[: self.execute_steps]
        self.chunks += 1
        return Action(np.clip(actions[:, :6], *self.joint_limits.T), np.clip(actions[:, 6], 0.0, self.gripper_max_m),
                      "policy", state["t_s"] + self.action_period_s, self.hold_s + self.action_period_s,
                      period_s=self.action_period_s)

    def require_chunk(self) -> None:
        """Validate the scheduling mode before the first move or a standalone scheduled prediction."""
        if self.inference != "chunk":
            raise ValueError("Scheduled inference needs a server of whole chunks")
        if self.next_s is None:
            self.next_s = -np.inf

    def act(self, state: dict, now_s: float) -> Action | None:
        """Predict one chunk when due. Repeated or older rows cannot restart the current chunk."""
        if self.next_s is None:
            self.require_chunk()
        if state.get("fault"):
            raise ActionRejected(state["fault"])
        if state["t_s"] < self.next_s:
            return None
        action = self.predict(state)
        self.next_s = state["t_s"] + len(action.joints_rad) * self.action_period_s
        # A hold extends the last command. It cannot make an expired prediction timely.
        if now_s + self.last_inference_s >= self.next_s:
            logging.warning("Skipped prediction after its last scheduled waypoint (%.0f ms old)",
                            1000 * (now_s + self.last_inference_s - state["t_s"]))
            return None
        # Start interpolation at the command that was active when the observation was taken.
        # The first predicted waypoint is due one model period later.
        return replace(action, start_s=state["t_s"],
                       joints_rad=np.vstack((state["command_rad"], action.joints_rad)),
                       gripper_m=np.r_[state["command_gripper_m"], action.gripper_m])
