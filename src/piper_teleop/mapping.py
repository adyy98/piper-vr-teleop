"""Maps one controller to one gripper: relative motion while the clutch is held."""

import numpy as np

from .protocol import Hand, Pose, from_rotvec, quat_conj, quat_mul, rotate, rotvec, yaw_quat


class OneEuro:
    """Low-pass filter whose cutoff rises with speed (Casiez et al., 2012)."""

    def __init__(self, min_cutoff: float, beta: float):
        self.min_cutoff, self.beta, self.x, self.dx = min_cutoff, beta, None, 0.0

    def __call__(self, x: np.ndarray, dt: float) -> np.ndarray:
        if self.min_cutoff <= 0 or self.x is None:
            self.x = np.array(x, float)
            return self.x
        alpha = lambda fc: 1 / (1 + 1 / (2 * np.pi * fc * dt))
        self.dx += alpha(1.0) * ((x - self.x) / dt - self.dx)
        self.x = self.x + alpha(self.min_cutoff + self.beta * np.linalg.norm(self.dx)) * (x - self.x)
        return self.x


class ClutchMapper:
    def __init__(self, cfg):
        self.cfg = cfg.mapping
        self.engaged = False
        self.contact = False  # something stops the arm from reaching its command
        self.gripper = 0.0  # 0 open, 1 closed
        self.raw_target: Pose | None = None  # exact mapping of the hand, used only to measure error
        self.target: Pose | None = None  # what the IK follows

    def engage(self, hand: Hand, ee: Pose, yaw: float, scale: float, t: float) -> None:
        self.engaged = True
        self.hand0, self.ee0, self.scale, self.t = hand.pose, ee, scale, t
        self.base_quat = ee.quat  # orientation anchor; moves when the leash slips
        self.yaw = yaw_quat(-yaw)
        self.slip = np.zeros(3)
        self.pos_filter = OneEuro(self.cfg.filter_min_cutoff, self.cfg.filter_beta)
        self.rot_filter = OneEuro(self.cfg.filter_min_cutoff, self.cfg.filter_beta)
        self.pos_filter(np.zeros(3), 1.0), self.rot_filter(np.zeros(3), 1.0)
        self.turn, self.velocity, self.spin = np.zeros(3), np.zeros(3), np.zeros(3)
        self.trigger_side = np.sign(hand.trigger - self.gripper)
        self.gripper_synced = abs(hand.trigger - self.gripper) < self.cfg.gripper_sync
        self.raw_target = self.target = ee

    def release(self) -> None:
        self.engaged = self.contact = False
        self.raw_target = self.target = None

    def _new_pose(self, hand: Hand, t: float) -> None:
        delta = self.scale * rotate(self.yaw, hand.pose.pos - self.hand0.pos)
        turn = rotate(self.yaw, rotvec(quat_mul(hand.pose.quat, quat_conj(self.hand0.quat))))
        angle = np.linalg.norm(turn)
        if angle > 1e-6:  # pick the equivalent angle nearest the last one, so turns past 180 degrees stay continuous
            axis = turn / angle
            turn = turn + axis * 2 * np.pi * np.round((self.turn @ axis - angle) / (2 * np.pi))
        self.turn = turn
        self.raw_target = Pose(self.ee0.pos + delta, quat_mul(from_rotvec(turn), self.ee0.quat))
        dt = max(t - self.t, 1e-3)
        self.t = t
        old_pos, old_rot = self.pos_filter.x, self.rot_filter.x
        self.velocity = (self.pos_filter(delta, dt) - old_pos) / dt
        self.spin = (self.rot_filter(turn, dt) - old_rot) / dt

    def update(self, hand: Hand, t: float, age: float, command: Pose, measured: Pose, speed: float) -> bool:
        """Advance the target. Returns True when the anchor slipped: the arm cannot follow or is pressing on something."""
        if t > self.t:
            self._new_pose(hand, t)
        # poses arrive at the headset rate; carrying on at the last velocity keeps the motion even in between
        ahead = min(max(age, 0.0), self.cfg.predict_max_s)
        wanted = self.ee0.pos + self.pos_filter.x + ahead * self.velocity + self.slip
        pos = np.clip(wanted, self.cfg.workspace_min, self.cfg.workspace_max)
        gap = pos - command.pos
        pos = pos - gap * max(0.0, 1 - self.cfg.leash / max(np.linalg.norm(gap), 1e-9))
        push = command.pos - measured.pos  # grows when contact stops the arm
        allowed = self.cfg.contact_gap + self.cfg.contact_lag_s * speed
        excess = push * max(0.0, 1 - allowed / max(np.linalg.norm(push), 1e-9))
        pos = pos - 0.2 * excess
        self.contact = bool(excess.any())
        slipped = np.linalg.norm(pos - wanted) > 1e-9
        self.slip += pos - wanted

        turn = from_rotvec(self.rot_filter.x + ahead * self.spin)
        quat = quat_mul(turn, self.base_quat)
        lead = rotvec(quat_mul(quat, quat_conj(command.quat)))
        if np.linalg.norm(lead) > self.cfg.leash_angle:
            quat = quat_mul(from_rotvec(lead * self.cfg.leash_angle / np.linalg.norm(lead)), command.quat)
            self.base_quat = quat_mul(quat_conj(turn), quat)
            slipped = True
        self.target = Pose(pos, quat)

        if not self.gripper_synced:
            diff = hand.trigger - self.gripper
            self.gripper_synced = abs(diff) < self.cfg.gripper_sync or np.sign(diff) != self.trigger_side
        if self.gripper_synced:
            self.gripper = hand.trigger
        return bool(slipped)
