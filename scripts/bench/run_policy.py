"""Run a model as a policy on the arm: background control, time-stamped action chunks, hold on silence.

    python -m scripts.bench.run_policy --arm mock --task "Hand the tissue to the person."

The main thread sends the latest observation to the policy server and stamps the returned chunk with
the time of that observation. `src.policy.model.ModelPolicy` hands the actions the checkpoint runs per prediction
(`n_action_steps` of the server's metadata) to the arm as one `src.robot.arm.Action`; the servo interpolates
between its waypoints. When the last of them is due the thread observes and predicts again; after that waypoint
plus `hold_after_chunk_s` and one action period the arm holds until the next chunk arrives. Before a run the arm
is brought to the ready pose by a planned motion. Only servers of whole chunks
(`inference: chunk`, what scripts.bench.finetune writes) are run here. The simulated arm has no cameras, so its
views are black pictures of the recorded sizes. Times are host monotonic seconds.
"""

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np

from src.robot.control import follow
from src.policy.model import ModelPolicy, state_vector
from src.robot.motion import ArmMotion, open_arm
from src.utils.config import load
from src.utils.dataset import view_shapes


def mock_observation(row: dict) -> dict:
    """Return black views of the recorded sizes and the measured state, for a run without cameras."""
    return {**{f"observation.images.{view}": np.zeros((*shape[1], 3), np.uint8)
               for view, shape in view_shapes().items()},
            "observation.state": state_vector(row)}


def run(policy: ModelPolicy, arm: ArmMotion, ready: np.ndarray, leave: threading.Event) -> None:
    """Bring the arm to the ready joints (rad) by a planned motion, then follow the policy until asked to leave."""
    arm.move_joints(ready, "free", leave.is_set)
    policy.state = arm.row

    with ThreadPoolExecutor(max_workers=1) as workers:
        control = workers.submit(follow, arm, policy, leave)
        control.add_done_callback(lambda _: leave.set())
        try:
            while not leave.is_set():
                leave.wait(max(0.0, policy.infer_once() - time.monotonic()))
        finally:
            leave.set()
            control.result()


def main() -> None:
    """Run a policy from the configured server on the simulated arm until Ctrl-C."""
    from src.policy.client import PolicyClient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=("mock",), required=True, help="policies are not run on the real arm yet"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=load("ports")["policy_server"])
    parser.add_argument("--task", required=True, help="instruction text given to the model")
    args = parser.parse_args()
    ready = np.deg2rad(np.asarray(load("policy")["ready_joints_deg"], float))
    with closing(PolicyClient(args.host, args.port)) as client:
        policy = ModelPolicy(client, mock_observation, args.task)
        if policy.inference != "chunk":
            raise ValueError("This program needs a server of whole chunks")
        arm = open_arm("policy", "sim", ready - np.deg2rad([0.0, 15.0, 0.0, 0.0, 0.0, 0.0]), 0.05)
        try:
            run(policy, arm, ready, threading.Event())
        except KeyboardInterrupt:
            print("Policy stopped.")
        finally:
            arm.close()
            if policy.chunks:
                print(f"Mean inference: {1000 * policy.inference_s / policy.chunks:.1f} ms, "
                      f"expired chunks: {policy.expired_chunks}/{policy.chunks}, "
                      f"steps at handoff: {policy.remaining_steps} remaining, {policy.skipped_steps} skipped.")


if __name__ == "__main__":
    main()
