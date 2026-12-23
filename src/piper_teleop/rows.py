"""One dataset row, read from the control core: the measured half before a command, the command half after it."""

import numpy as np

from .assist import MODES
from .ik import BLOCKERS
from .protocol import Pose
from .scene import ARMS, GRIPPER_MAX


def flat(pose: Pose | None) -> np.ndarray:
    return np.full(7, np.nan) if pose is None else np.concatenate([pose.pos, pose.quat])


def block_code(core, name: str) -> int:
    """0 when nothing holds the arm back, else the place in BLOCKERS, counted from 1."""
    label = core.ik.blocked[name]
    return BLOCKERS.index(label) + 1 if label else 0


def observe(core) -> dict:
    """Measured half of a row, taken before this tick's command."""
    d, state, vel, ee = core.data, [], [], []
    poses = core.object_poses()
    objects = np.concatenate([np.concatenate(poses[n]) for n in core.task.objects])
    for name, arm in core.arms.items():
        state += [*d.qpos[arm.q], d.qpos[arm.finger_q[0]] - d.qpos[arm.finger_q[1]]]
        vel += [*d.qvel[arm.v], d.qvel[arm.finger_v[0]] - d.qvel[arm.finger_v[1]]]
        ee += [*flat(core.ee_measured(name))]
    return {"observation.state": state, "observation.velocity": vel, "observation.ee_pose": ee,
            "observation.environment_state": objects}  # fmt: skip


def complete(core, row: dict, frame, wall_time: float) -> dict:
    """Adds the command half: what was sent in this tick, and the operator input behind it."""
    action, target, raw, vr, tracked, inputs = [], [], [], [], [], []
    for name in ARMS:
        action += [*core.ik.q(name), 2 * GRIPPER_MAX * (1 - core.maps[name].gripper)]
        target += [*flat(core.goal[name] or core.ik.ee(name))]
        raw += [*flat(core.maps[name].target or core.ik.ee(name))]
    poses = [frame.head, *(frame.hands[n].pose for n in ARMS)] if frame else [None] * 3
    for pose in poses:
        vr += [*flat(pose)] if pose else [0.0] * 7
        tracked.append(pose is not None)
    for name in ARMS:
        inputs += [frame.hands[name].grip, frame.hands[name].trigger] if frame else [0.0, 0.0]
    row = row | {
        "action": action, "action.ee_target": target, "observation.vr": vr, "observation.vr_tracked": tracked,
        "observation.vr_input": inputs, "engaged": [core.supervisor.held[n] for n in ARMS],
        "action.ee_target_raw": raw, "holding": [core.help.holding[n] for n in ARMS],
        "assist": [MODES.index(core.help.mode), *(np.linalg.norm(core.help.offset[n]) for n in ARMS)],
        "blocked": [block_code(core, n) for n in ARMS],
    }  # fmt: skip
    return {k: np.asarray(v, np.float32) for k, v in row.items()} | {"wall_time": np.array([wall_time], np.float64)}
