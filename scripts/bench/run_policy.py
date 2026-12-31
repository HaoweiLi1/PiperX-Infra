"""Follow a chunk policy on a mock or station arm until Ctrl-C, with RGB views and measured radian/metre state.

    python -m scripts.bench.run_policy --arm mock --images mujoco --task "Move the arm."

Each prediction runs alongside the servo and is timed from the observed state in host monotonic seconds.
"""

import argparse
import threading
from contextlib import closing, nullcontext

import numpy as np

from src.camera.cameras import CameraViews, cache_readers, rendered_views
from src.policy.model import ModelPolicy, PolicyClient
from src.robot.control import follow
from src.robot.model import joint_position_limits
from src.robot.motion import ArmMotion, open_arm
from src.utils.config import load
from src.utils.dataset import ACTION_SOURCES, ROBOT_TYPES, observation, view_shapes


def mock_observation(row: dict) -> dict:
    """Return black views of the recorded sizes and the measured state, for a run without cameras."""
    images = {view: np.zeros((*size, 3), np.uint8) for view, (_, size) in view_shapes().items()}
    return observation(images, row["measured_rad"], row["measured_gripper_m"])


def observations(source: str):
    """Open an observation provider for the duration of one policy episode."""
    if source == "mujoco":
        return rendered_views()
    if source == "cameras":
        views = CameraViews(cache_readers(), load("recording"))
        views.read_images()
        return nullcontext(views.from_servo)
    return nullcontext(mock_observation)


def run(policy: ModelPolicy, arm: ArmMotion, ready: np.ndarray | None, leave: threading.Event) -> None:
    """Only the mock arm moves to ready (rad). The station starts from the measured pose."""
    policy.require_chunk()
    try:
        if ready is not None:
            arm.move_joints(ready, "free", leave.is_set)
        follow(arm, policy, leave)
    finally:
        leave.set()


def main() -> None:
    """Run a policy from the configured server on a mock or station arm until Ctrl-C."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("mock", "real"), required=True)
    parser.add_argument("--confirm-clear", action="store_true", help="confirm the station workspace is clear")
    parser.add_argument("--images", choices=("black", "mujoco", "cameras"), default="black",
                        help="black test frames, rendered arm, or station camera caches")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    parser.add_argument("--task", required=True, help="instruction text given to the model")
    args = parser.parse_args()
    real = args.arm == "real"
    if real and (args.images != "cameras" or not args.confirm_clear):
        parser.error("--arm real requires --images cameras and --confirm-clear")
    ready = start = None
    if not real:
        ready = np.deg2rad(load("policy")["ready_joints_deg"])
        start = ready - np.deg2rad([0.0, 15.0, 0.0, 0.0, 0.0, 0.0])
    with closing(PolicyClient(args.host, args.port)) as client, observations(args.images) as observe:
        policy = ModelPolicy(client, observe, args.task, np.asarray(joint_position_limits()),
                             load("robot")["gripper"]["max_opening_m"])
        if real:
            policy.require_chunk()
            contract = client.metadata
            if (contract.get("robot_type") != ROBOT_TYPES[False] or "views" not in contract
                    or contract.get("action_source") not in ACTION_SOURCES):
                raise ValueError("The station requires a piper_x checkpoint with declared views and action source")
        try:
            with closing(open_arm("policy", "real" if real else "sim", start, 0.05)) as arm:
                run(policy, arm, ready, threading.Event())
        except KeyboardInterrupt:
            print("Policy stopped.")
        finally:
            if policy.chunks:
                print(f"Mean inference: {1000 * policy.inference_s / policy.chunks:.1f} ms "
                      f"over {policy.chunks} predictions.")


if __name__ == "__main__":
    main()
