"""Follow a chunk policy on the simulated arm until Ctrl-C, with RGB views and measured radian/metre state.

    python -m scripts.bench.run_policy --arm mock --images mujoco --task "Move the arm."

Each prediction runs alongside the servo and is timed from the observed state in host monotonic seconds.
"""

import argparse
import threading
import time
from contextlib import closing, nullcontext

import numpy as np

from src.camera.cameras import CameraViews, cache_readers, rendered_views
from src.policy.model import ModelPolicy, PolicyClient
from src.robot.control import following
from src.robot.motion import ArmMotion, open_arm
from src.utils.config import load
from src.utils.dataset import observation, view_shapes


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
        return nullcontext(views.from_servo)
    return nullcontext(mock_observation)


def run(policy: ModelPolicy, arm: ArmMotion, ready: np.ndarray, leave: threading.Event) -> None:
    """Bring the arm to the ready joints (rad) by a planned motion, then follow the policy until asked to leave."""
    policy.require_chunk()
    arm.move_joints(ready, "free", leave.is_set)
    policy.state = arm.row

    with following(arm, policy, leave):
        while not leave.is_set():
            leave.wait(max(0.0, policy.infer_once() - time.monotonic()))


def main() -> None:
    """Run a policy from the configured server on the simulated arm until Ctrl-C."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=("mock",), required=True, help="policies are not run on the real arm yet"
    )
    parser.add_argument("--images", choices=("black", "mujoco", "cameras"), default="black",
                        help="black test frames, rendered arm, or station camera caches")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=load("ports")["policy_server"])
    parser.add_argument("--task", required=True, help="instruction text given to the model")
    args = parser.parse_args()
    ready = np.deg2rad(np.asarray(load("policy")["ready_joints_deg"], float))
    start = ready - np.deg2rad([0.0, 15.0, 0.0, 0.0, 0.0, 0.0])
    with (closing(PolicyClient(args.host, args.port)) as client, observations(args.images) as observe,
          closing(open_arm("policy", "sim", start, 0.05)) as arm):
        policy = ModelPolicy(client, observe, args.task, arm.joint_limits, arm.gripper_max_m)
        try:
            run(policy, arm, ready, threading.Event())
        except KeyboardInterrupt:
            print("Policy stopped.")
        finally:
            if policy.chunks:
                print(f"Mean inference: {1000 * policy.inference_s / policy.chunks:.1f} ms "
                      f"over {policy.chunks} predictions.")


if __name__ == "__main__":
    main()
