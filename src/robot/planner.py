"""Plan step motions: joint moves, straight TCP lines and waypoint paths, checked and timed, without an arm.

PTP goes straight in joint space to an inverse-kinematics solution of the target pose; LIN and waypoint paths
follow straight TCP lines sampled densely. Each step's path is checked against the table and the arm itself
(src.robot.collision), timed rest to rest with TOPP-RA inside the limits of `config/robot.yaml` scaled
by the step's motion profile, and sampled at the servo rate. A step with a blend radius that is followed by
another step of the batch does not stop at its target: the next step starts while the TCP is within that radius
of the target, the two motions add, and the arm passes the target inside the radius; the overlap is as long as
the limits and the collision check allow, and the two steps are timed with a little less acceleration when that
lets a corner fit. A target the arm reverses at keeps its stop. The last step of a batch ends at rest. A plan
that leaves the URDF joint limits (also one that starts outside them) is refused.

A plan is a dict with `positions` (joint samples, one per servo tick), `start_rad`, `end_rad`,
`duration_s` and `opening_m`; `src.robot.motion.ArmMotion.execute` runs it. Poses are `base_link` metres
with (x, y, z, w) quaternions, joints radians, gripper openings metres, times seconds.
"""

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from src.robot.arm import ActionRejected
from src.robot.collision import station_model
from src.robot.ik import Chain
from src.robot.servo import COLLISION_EPSILON_M, FEASIBLE_MARGIN
from src.utils.config import load
from src.utils.robot_model import joint_position_limits

LINE_STEP_M = 0.005  # TCP distance between solved samples of a straight line, metres.
LINE_STEP_RAD = math.radians(2.0)  # TCP rotation between solved samples of a straight line, radians.
JOINT_STEP_RAD = 0.02  # Largest joint change between collision-checked samples of a joint move, radians.
BRANCH_STEP_RAD = 0.3  # A larger joint jump between line samples means the solution changed branch.
POSITION_TOLERANCE_M = 5e-4  # A joint solution must reach the target position this closely, metres.
ROTATION_TOLERANCE_RAD = math.radians(0.2)  # ... and the target rotation this closely, radians.
# Two steps that meet at a blended target are timed with at least this share of their profile's
# acceleration when that lets them pass the target in motion; a corner that needs less stops.
BLEND_ACCELERATION_SHARE = 0.75
BLEND_SLACK = 1.03  # Margin on that share: the added acceleration is not exactly proportional to it.
# Starting points of the target solve besides the current joints: mid-range and two elbow-up postures.
SEEDS_RAD = ((0.0, math.pi / 2, -math.pi / 2, 0.0, 0.0, 0.0), (0.0, math.pi / 3, -math.pi / 3, 0.0, 0.0, 0.0))


def pose_matrix(target: dict) -> np.ndarray:
    """Return the 4x4 transform of a target with `position_m` and `quaternion_xyzw`."""
    pose = np.eye(4)
    pose[:3, 3] = target["position_m"]
    pose[:3, :3] = Rotation.from_quat(target["quaternion_xyzw"]).as_matrix()
    return pose


class Planner:
    """Turn arm steps into joint samples on one kinematic chain."""

    def __init__(self, chain: Chain):
        robot = load("robot")
        limits = robot["limits"]
        self.chain = chain
        self.profiles = robot["motion"]["profiles"]
        self.period_s = 1 / robot["servo"]["rate_hz"]
        self.max_speed = math.radians(limits["max_joint_speed_deg_s"])
        self.max_acceleration = math.radians(limits["max_joint_acceleration_deg_s2"])
        self.tcp_speed = limits["max_tcp_speed_m_s"]
        self.tcp_acceleration = limits["max_tcp_acceleration_m_s2"]
        self.tcp_rotation_speed = limits["max_tcp_rotation_speed_rad_s"]
        self.max_blend_radius_m = limits["max_blend_radius_m"]
        self.position_tolerance = math.radians(robot["servo"]["position_tolerance_deg"])  # At a plan's start and end.
        self.joint_limits = np.array(joint_position_limits())
        self.gripper_max_m = robot["gripper"]["max_opening_m"]

    def fk(self, joints_rad) -> dict:
        """Return the TCP pose of a joint vector."""
        pose = self.chain.fk(np.asarray(joints_rad, float))
        return dict(
            position_m=pose[:3, 3].tolist(),
            quaternion_xyzw=Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
        )

    def plan(self, start_rad, steps: list[dict], opening_m: float) -> dict:
        """Plan a batch of arm steps from start_rad, ending at rest; ValueError names what blocks it.

        A step's `blend_radius_m` lets the arm pass its target within that distance on the way to the next
        step of the batch instead of stopping there.
        """
        joints = np.asarray(start_rad, float)
        paths = []
        for step in steps:
            target = pose_matrix(step["target"])
            if step["planner"] == "PTP":
                path = self._joint_path(joints, self._solve(target, joints))
            elif step["planner"] == "LIN":
                path = self._line_path(joints, [target])
            else:
                raise ValueError(f"Unknown planner {step['planner']}")
            paths.append(self._checked(path, opening_m, step["name"]))
            joints = path[-1]

        def timed(index: int, share: float = 1.0) -> np.ndarray:
            """Return step index sampled at the servo rate with that share of its profile's acceleration."""
            step = steps[index]
            return self._timed(paths[index], step["profile"], cartesian=step["planner"] == "LIN",
                               acceleration_share=share)

        motions = [timed(index) for index in range(len(steps))]
        shares = np.ones(len(steps))
        for index in range(len(steps) - 1):
            if steps[index]["blend_radius_m"] > self.max_blend_radius_m:
                raise ValueError(f"{steps[index]['name']}: the blend radius exceeds "
                                 f"{self.max_blend_radius_m * 1000:g} mm")
            if steps[index]["blend_radius_m"] > 0:
                # Two motions that add at a corner need more acceleration than either alone; when a
                # little less acceleration on both lets the corner fit, they are timed that gently.
                use = self._blend(motions[index], motions[index + 1], steps[index], steps[index + 1], opening_m)[1]
                if 1.0 < use <= 1.0 / BLEND_ACCELERATION_SHARE:
                    shares[index:index + 2] = np.minimum(shares[index:index + 2], 1.0 / (use * BLEND_SLACK))
        positions = np.asarray(start_rad, float)[None]
        free = 0  # Trailing samples of `positions` that belong to the previous step alone.
        for index, step in enumerate(steps):
            motion = motions[index] if shares[index] == 1.0 else timed(index, shares[index])
            overlap = 0
            if index and steps[index - 1]["blend_radius_m"] > 0:
                overlap = self._blend(positions[-1 - free:], motion, steps[index - 1], step, opening_m)[0]
            positions = self._joined(positions, motion, overlap)
            free = len(motion) - 1 - overlap
        return self._plan([positions], start_rad, opening_m)

    @staticmethod
    def _joined(before: np.ndarray, after: np.ndarray, overlap: int) -> np.ndarray:
        """Return `before` followed by `after`, the first `overlap` ticks of `after` added onto its end."""
        split = len(before) - 1 - overlap
        return np.concatenate([before[:split], before[split:] + (after[:overlap + 1] - after[0]),
                               after[overlap + 1:]])

    def _blend(self, before: np.ndarray, after: np.ndarray, first: dict, second: dict,
               opening_m: float) -> tuple[int, float]:
        """Return how many ticks the second step may start before the first one stops, and the need.

        `before` is the timed first step, `after` the timed second one. The second step starts while the
        TCP of the first is within its blend radius of the target, and the two motions add over those
        ticks. The longest such overlap is taken whose samples stay inside the station limits at the larger
        of the two profiles (joint speed and acceleration; between two straight lines also the TCP limits)
        and go no deeper into contact than the first step's start; 0 is the plain rest at the target.
        The need is the acceleration of the longest overlap as a multiple of its limit.
        """
        target, radius_m = self.chain.fk(before[-1])[:3, 3], first["blend_radius_m"]
        inside = 0
        while (inside < min(len(before), len(after)) - 1
               and np.linalg.norm(self.chain.fk(before[-2 - inside])[:3, 3] - target) <= radius_m):
            inside += 1
        profiles = [self.profiles[step["profile"]] for step in (first, second)]
        fractions = {space: np.maximum(*(profile[space] for profile in profiles)) for space in ("joint", "tcp")}
        cartesian = first["planner"] == second["planner"] == "LIN"
        model = station_model()
        allowed = model.penetration(before[0], opening_m)[0] + COLLISION_EPSILON_M
        need = 0.0
        for overlap in range(inside, 0, -1):
            joined = self._joined(before, after, overlap)
            # Only the overlap can differ from the two admitted motions; two neighbours on each side
            # cover every changed speed and acceleration.
            changed = len(before) - overlap
            speed, acceleration = self._limit_use(joined[max(0, changed - 2):len(before) + 2], fractions,
                                                  cartesian)
            if overlap == inside:
                need = acceleration
            if (max(speed, acceleration) <= FEASIBLE_MARGIN
                    and all(model.penetration(sample, opening_m)[0] <= allowed
                            for sample in joined[changed:len(before)])):
                return overlap, need
        return 0, need

    def _limit_use(self, samples: np.ndarray, fractions: dict, cartesian: bool) -> tuple[float, float]:
        """Return the largest speed and acceleration of per-tick samples as multiples of their limits.

        The limits are the station's joint limits, with the TCP limits when cartesian, scaled by the
        (speed, acceleration) fractions of `joint` and `tcp`.
        """
        period = self.period_s
        velocity = np.diff(samples, axis=0) / period
        speed = float(np.max(np.abs(velocity))) / (self.max_speed * fractions["joint"][0])
        acceleration = (float(np.max(np.abs(np.diff(velocity, axis=0)))) / period
                        / (self.max_acceleration * fractions["joint"][1]))
        if cartesian:
            fractions = fractions["tcp"]
            poses = [self.chain.fk(joints) for joints in samples]
            linear = np.diff([pose[:3, 3] for pose in poses], axis=0) / period
            rotations = Rotation.from_matrix([pose[:3, :3] for pose in poses])
            turning = (rotations[:-1].inv() * rotations[1:]).magnitude() / period
            change = np.linalg.norm(np.diff(linear, axis=0), axis=1) / period
            speed = max(speed,
                        float(np.max(np.linalg.norm(linear, axis=1))) / (self.tcp_speed * fractions[0]),
                        float(np.max(turning)) / (self.tcp_rotation_speed * fractions[0]))
            acceleration = max(acceleration, float(np.max(change)) / (self.tcp_acceleration * fractions[1]))
        return speed, acceleration

    def plan_joints(self, start_rad, goal_rad, profile: str, opening_m: float) -> dict:
        """Plan a straight joint-space motion to the goal joints, ending at rest."""
        path = self._joint_path(np.asarray(start_rad, float), np.asarray(goal_rad, float))
        timed = self._timed(self._checked(path, opening_m, "joint motion"), profile, cartesian=False)
        return self._plan([timed], start_rad, opening_m)

    def _plan(self, samples: list[np.ndarray], start_rad, opening_m) -> dict:
        """Assemble the per-tick samples of a plan; ValueError when a sample leaves the URDF joint limits."""
        positions = np.concatenate(samples)
        low, high = self.joint_limits[:, 0], self.joint_limits[:, 1]
        outside = np.flatnonzero(np.any((positions < low) | (positions > high), axis=0))
        if outside.size:
            joints = ", ".join(f"J{index + 1}" for index in outside)
            where = "starts" if np.any((positions[0] < low) | (positions[0] > high)) else "would move"
            raise ActionRejected(f"The arm {where} outside the URDF joint limits ({joints})")
        return dict(
            positions=positions,
            start_rad=list(start_rad),
            end_rad=positions[-1].tolist(),
            duration_s=(len(positions) - 1) * self.period_s,
            opening_m=opening_m,
        )

    def _solve(self, target: np.ndarray, seed: np.ndarray, *, evaluations: int = 200) -> np.ndarray:
        """Return joints that reach the target pose, preferring the solution nearest the seed."""
        for start in (seed, *(np.asarray(other) for other in SEEDS_RAD)):
            result = self.chain.solve(target, start, rotation_weight=1.0, max_evaluations=evaluations)
            reached = self.chain.fk(result.x)
            if (
                np.linalg.norm(reached[:3, 3] - target[:3, 3]) <= POSITION_TOLERANCE_M
                and Rotation.from_matrix(reached[:3, :3] @ target[:3, :3].T).magnitude()
                <= ROTATION_TOLERANCE_RAD
            ):
                return result.x
        raise ValueError("The target pose is outside the arm's reach")

    def _joint_path(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Return the straight joint-space path from start to goal, sampled for collision checking."""
        count = max(1, math.ceil(float(np.max(np.abs(goal - start))) / JOINT_STEP_RAD))
        return start + np.linspace(0.0, 1.0, count + 1)[:, None] * (goal - start)

    def _line_path(self, start: np.ndarray, targets: list[np.ndarray]) -> np.ndarray:
        """Return joints along straight TCP lines from the start pose through the targets."""
        path = [start]
        pose = self.chain.fk(start)
        for target in targets:
            linear = float(np.linalg.norm(target[:3, 3] - pose[:3, 3]))
            rotations = Rotation.from_matrix([pose[:3, :3], target[:3, :3]])
            angular = float((rotations[0].inv() * rotations[1]).magnitude())
            count = max(1, math.ceil(max(linear / LINE_STEP_M, angular / LINE_STEP_RAD)))
            slerp = Slerp([0.0, 1.0], rotations)
            for fraction in np.linspace(0.0, 1.0, count + 1)[1:]:
                sample = np.eye(4)
                sample[:3, 3] = pose[:3, 3] + fraction * (target[:3, 3] - pose[:3, 3])
                sample[:3, :3] = slerp(fraction).as_matrix()
                joints = self._solve_near(sample, path[-1])
                path.append(joints)
            pose = target
        return np.array(path)

    def _solve_near(self, target: np.ndarray, previous: np.ndarray) -> np.ndarray:
        """Return the joints of one line sample continuing from the previous sample's solution."""
        result = self.chain.solve(target, previous, rotation_weight=1.0, max_evaluations=60)
        reached = self.chain.fk(result.x)
        if (
            np.linalg.norm(reached[:3, 3] - target[:3, 3]) > POSITION_TOLERANCE_M
            or Rotation.from_matrix(reached[:3, :3] @ target[:3, :3].T).magnitude() > ROTATION_TOLERANCE_RAD
            or float(np.max(np.abs(result.x - previous))) > BRANCH_STEP_RAD
        ):
            raise ValueError("The straight line leaves the arm's reach")
        return result.x

    def _checked(self, path: np.ndarray, opening_m: float, name: str) -> np.ndarray:
        """Return the path when no sample goes deeper into contact than its start; else ValueError."""
        model = station_model()
        allowed = model.penetration(path[0], opening_m)[0] + COLLISION_EPSILON_M
        for joints in path[1:]:
            depth, parts = model.penetration(joints, opening_m)
            if depth > allowed:
                raise ActionRejected(f"{name}: the path collides ({parts})")
        return path

    def _timed(self, path: np.ndarray, profile: str, *, cartesian: bool,
               acceleration_share: float = 1.0) -> np.ndarray:
        """Return the path sampled at the servo rate, rest to rest inside the profile's limits.

        acceleration_share is the part of the profile's acceleration the timing may use.
        """
        import toppra
        import toppra.algorithm
        import toppra.constraint

        joint, tcp = self.profiles[profile]["joint"], self.profiles[profile]["tcp"]
        lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        keep = np.r_[True, np.diff(lengths) > 1e-12]
        if lengths[-1] < 1e-9 or keep.sum() < 2:
            return path[[0, -1]]
        spline = toppra.SplineInterpolator(lengths[keep] / lengths[-1], path[keep], bc_type="natural")
        velocity = np.full(6, self.max_speed * joint[0])
        acceleration = np.full(6, self.max_acceleration * joint[1] * acceleration_share)
        solver = toppra.algorithm.TOPPRA(
            [
                toppra.constraint.JointVelocityConstraint(np.c_[-velocity, velocity]),
                toppra.constraint.JointAccelerationConstraint(np.c_[-acceleration, acceleration]),
            ],
            spline,
            parametrizer="ParametrizeConstAccel",
        )
        trajectory = solver.compute_trajectory(0.0, 0.0)
        if trajectory is None:
            raise ActionRejected("The path cannot be timed inside the joint limits")
        period = self.period_s
        duration = float(trajectory.duration)
        if cartesian:
            # Stretch the timing until the TCP stays inside the profile's translation and rotation limits.
            times = np.linspace(0.0, duration, max(2, math.ceil(duration / period) + 1))
            poses = [self.chain.fk(joints) for joints in trajectory(times)]
            dt = times[1] - times[0]
            linear = np.diff([pose[:3, 3] for pose in poses], axis=0) / dt
            rotations = Rotation.from_matrix([pose[:3, :3] for pose in poses])
            turning = (rotations[:-1].inv() * rotations[1:]).magnitude() / dt
            change = np.linalg.norm(np.diff(linear, axis=0), axis=1) / dt if len(linear) > 1 else np.zeros(1)
            duration *= max(
                1.0,
                float(np.max(np.linalg.norm(linear, axis=1))) / (self.tcp_speed * tcp[0]),
                float(np.max(turning)) / (self.tcp_rotation_speed * tcp[0]),
                math.sqrt(float(np.max(change)) / (self.tcp_acceleration * tcp[1] * acceleration_share)),
            )
        ticks = max(1, math.ceil(duration / period))
        timed = trajectory(np.linspace(0.0, float(trajectory.duration), ticks + 1))
        timed[0], timed[-1] = path[0], path[-1]
        return timed
