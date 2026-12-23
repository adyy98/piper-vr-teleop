"""Grasp help: shows when closing the fingers would hold something, and can pull the target onto it.

It needs object poses. In simulation they are exact; on a real arm they would come from a tracker.
"""

import numpy as np

from .protocol import Pose, rotate
from .scene import ARMS, GRIPPER_MAX

MODES = ("off", "cue", "pull")


class GraspHelp:
    def __init__(self, cfg, task):
        if cfg.assist.mode not in MODES:
            raise ValueError(f"assist.mode must be one of {', '.join(MODES)}")
        self.cfg, self.task, self.mode = cfg.assist, task, cfg.assist.mode
        self.offset = {n: np.zeros(3) for n in ARMS}
        self.rearmed = dict.fromkeys(ARMS, True)  # after a release, no pull until the hand has moved away
        self.stalled = dict.fromkeys(ARMS, 0.0)
        self.holding = dict.fromkeys(ARMS, False)
        self.near: dict[str, dict | None] = dict.fromkeys(ARMS)

    def next_mode(self) -> None:
        self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]

    def sense(self, name: str, tcp: Pose, opening: float, command: float, bodies: dict, dt: float) -> None:
        """`opening` and `command` are finger-to-finger distances [m]; `bodies` maps name to (position, quaternion)."""
        blocked = opening - command > self.cfg.hold_gap
        self.stalled[name] = self.stalled[name] + dt if blocked else 0.0
        self.holding[name] = self.stalled[name] > self.cfg.hold_time_s
        best = None
        if self.mode != "off":
            for label, grasp in self.task.grasps.items():
                pos, quat = bodies[grasp.body]
                point = pos + rotate(quat, np.array(grasp.point, float))
                distance = float(np.linalg.norm(point - tcp.pos))
                if distance < self.cfg.range and (best is None or distance < best["distance"]):
                    best = {"name": label, "p": point, "distance": distance, "half": grasp.half}
        if best:
            conj = tcp.quat * [1, -1, -1, -1]
            x, y, z = np.abs(rotate(conj, best["p"] - tcp.pos))  # fingers close along y, approach along z
            best["aligned"] = bool(
                x < self.cfg.tolerance and z < self.cfg.tolerance and y + best["half"] < opening / 2 and not self.holding[name]
            )
        self.near[name] = best

    def correct(self, name: str, target: Pose, closed: bool, dt: float) -> Pose:
        """Smooth, bounded pull towards the grasp point. It depends only on distance, so the hand can always move away."""
        near, radius, offset = self.near[name], self.cfg.pull_radius, self.offset[name]
        gap = near["p"] - target.pos if near else np.full(3, np.inf)
        distance = np.linalg.norm(gap)
        if closed or self.holding[name]:
            self.rearmed[name] = False
            wanted = offset  # moving the correction while holding would drag the object
        else:
            self.rearmed[name] |= bool(distance > radius)
            pull = self.mode == "pull" and self.rearmed[name] and distance < radius
            wanted = gap * self.cfg.pull_strength * (1 - (distance / radius) ** 2) ** 2 if pull else np.zeros(3)
        step = wanted - offset
        limit = self.cfg.pull_speed * dt
        self.offset[name] = offset + step * min(1.0, limit / max(np.linalg.norm(step), 1e-9))
        return Pose(target.pos + self.offset[name], target.quat)

    def release(self, name: str) -> None:
        self.offset[name] = np.zeros(3)

    def message(self, name: str) -> dict:
        near = self.near[name]
        grasp = near and {"name": near["name"], "p": near["p"].tolist(), "aligned": near["aligned"], "distance": near["distance"]}
        return {"grasp": grasp, "holding": self.holding[name], "pull": float(np.linalg.norm(self.offset[name]))}


def opening_of(gripper: float) -> float:
    """Commanded finger-to-finger distance for a gripper value (0 open, 1 closed)."""
    return 2 * GRIPPER_MAX * (1 - gripper)
