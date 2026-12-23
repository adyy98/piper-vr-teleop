"""Closed-loop test of a policy that commands joints: the same IK limits, collision avoidance, servo and physics as live control."""

from dataclasses import dataclass

import numpy as np

from .control import TeleopCore
from .quality import sparc
from .scene import ARMS, GRIPPER_MAX
from .tasks import BIN_HALF, BIN_HEIGHT

HOLD_DONE_S = 1.0  # the task must stay complete this long
JOINTS = np.r_[0:6, 7:13]  # without the two grippers


@dataclass
class Observation:
    """What a policy may see. Object poses are left out on purpose."""

    state: np.ndarray  # measured joints and gripper openings (14)
    qpos: np.ndarray  # for the renderer only


def random_starts(core: TeleopCore, rng, inner: float, outer: float, yaw: float) -> dict:
    """Object starts up to `outer` from the usual place in x and y. With `inner` > 0 at least one object is further than that."""
    while True:
        core.rng, core.cfg.scene.randomize, core.cfg.scene.randomize_yaw = rng, outer, yaw
        core.reset_objects()
        poses = {n: core.object_poses()[n] for n in core.task.objects}
        usual = [core.model.qpos0[core.model.joint(n).qposadr[0] :][:2] for n in poses]
        if max(np.abs(p[:2] - u).max() for (p, _), u in zip(poses.values(), usual)) >= inner:
            return poses


class JointFollower:
    """Sends joint positions through the bimanual QP, so that every hard limit stays active."""

    def __init__(self, core: TeleopCore):
        self.core = core
        self.last = None

    def step(self, action: np.ndarray) -> bool:
        core, c = self.core, self.core.cfg.ik
        goal, moved = action.reshape(2, 7), np.zeros((2, 6))
        if self.last is not None:
            moved = goal[:, :6] - self.last
        self.last = goal[:, :6].copy()
        posture = {}
        for i, a in enumerate(ARMS):
            now = core.ik.q(a)
            rest = goal[i, :6] - now - moved[i]
            # close what is left only as fast as the joints can brake, else they swing around the goal
            most = np.sqrt(2 * c.brake_share * c.max_acceleration * np.abs(rest)) * core.dt
            posture[a] = now + moved[i] + np.clip(rest, -most, most)
            core.maps[a].gripper = float(np.clip(1 - goal[i, 6] / (2 * GRIPPER_MAX), 0, 1))
        ok = core.ik.step({}, {a: core.maps[a].gripper for a in ARMS}, core.dt, posture)
        core._apply()
        core.simulate()
        return ok


def in_bin(core: TeleopCore) -> dict[str, bool]:
    poses = core.object_poses()
    gap = {n: poses[n][0] - poses["bin"][0] for n in core.task.objects}
    return {n: bool(np.abs(g[:2]).max() < BIN_HALF and g[2] < BIN_HEIGHT + 0.01) for n, g in gap.items()}


def measured(core: TeleopCore) -> np.ndarray:
    d = core.data
    return np.concatenate([[*d.qpos[a.q], d.qpos[a.finger_q[0]] - d.qpos[a.finger_q[1]]] for a in core.arms.values()])


def rollout(cfg, policy, starts: dict | None, seconds: float, execute: int, on_frame=None) -> dict:
    """`policy(observation, frame)` returns the next joint commands (n, 14) at the recording rate; `execute` of them are used."""
    core = TeleopCore(cfg)
    if starts:
        core.reset_objects(starts)
    follower, every = JointFollower(core), cfg.timing.control_hz // cfg.timing.record_hz
    start_z = {n: core.object_poses()[n][0][2] for n in core.task.objects}
    lifted, needed = dict.fromkeys(start_z, 0.0), round(HOLD_DONE_S * cfg.timing.control_hz)
    chunk, k0, done_for, bad, log = None, 0, 0, 0.0, []
    touch, failure = [0, 0], None
    for k in range(round(seconds * cfg.timing.control_hz)):
        frame = k // every
        if k % every == 0:
            if on_frame:
                on_frame(core)
            if chunk is None or frame - k0 >= execute:
                chunk, k0 = np.asarray(policy(Observation(measured(core), core.data.qpos.copy()), frame), float), frame
            log.append(np.concatenate([core.ee_measured(a).pos for a in ARMS] + [core.ik.q(a) for a in ARMS]))
        at = min(k / every - k0, len(chunk) - 1)
        i = min(int(at), len(chunk) - 2) if len(chunk) > 1 else 0
        action = chunk[i] + (at - i) * (chunk[i + 1] - chunk[i]) if len(chunk) > 1 else chunk[0]
        ok = follower.step(action)
        error = max(np.abs(core.ik.q(n) - core.data.qpos[a.q]).max() for n, a in core.arms.items())
        bad = bad + core.dt if error > cfg.safety.following_fault or not ok else 0.0
        if bad > cfg.safety.fault_delay_s:
            failure = "the arm did not follow its command"
            break
        touch = [t + x for t, x in zip(touch, core.touching())]
        for n, (p, _) in core.object_poses().items():
            if n in lifted:
                lifted[n] = max(lifted[n], p[2] - start_z[n])
        done_for = done_for + 1 if core.success() else 0
        if done_for >= needed:
            break
    log, fps = np.array(log), cfg.timing.record_hz
    speed = [np.linalg.norm(np.diff(log[:, i : i + 3], axis=0), axis=1) * fps for i in (0, 3)]
    jerk = np.diff(log[:, 6:], 3, axis=0) * fps**3
    return {
        "success": bool(core.success() and not failure), "in_bin": in_bin(core), "lifted": {n: bool(v > 0.03) for n, v in lifted.items()},
        "seconds": round((k + 1) * core.dt, 2), "failure": failure,
        "arms_touch_s": round(touch[0] * core.dt, 2), "table_touch_s": round(touch[1] * core.dt, 2),
        "sparc": [round(sparc(s, fps), 2) if s.max() > 0.05 else None for s in speed],
        "jerk_rms": round(float(np.sqrt((jerk**2).mean())), 1) if len(jerk) else None,
    }  # fmt: skip
