"""Where the joint commands go and where the measured joints come from: the simulated arms, or real ones."""

from dataclasses import dataclass
from typing import Protocol

import mujoco
import numpy as np

from .scene import GRIPPER_MAX


@dataclass
class ArmCommand:
    q: np.ndarray  # joint angles [rad]
    qd: np.ndarray  # joint speeds of the same command [rad/s]
    gripper: float  # 0 open, 1 closed


@dataclass
class ArmLimits:
    """What the arms allow, where it is less than the model allows."""

    low: np.ndarray
    high: np.ndarray
    speed: np.ndarray


class ArmBackend(Protocol):
    """Both arms. After `advance`, the model state given at construction holds the measured joints."""

    limits: ArmLimits | None
    fault: str | None  # why the arms hold still, or None

    def start(self) -> dict[str, np.ndarray] | None:
        """Bring the arms up without moving them. Returns the joints the command must begin from; None keeps it."""

    def send(self, commands: dict[str, ArmCommand]) -> None:
        """Called once per control tick."""

    def advance(self) -> None:
        """End of the tick: bring the model state up to date."""

    def hold(self, reason: str) -> None:
        """Stop following commands until `resume`."""

    def resume(self) -> dict[str, np.ndarray] | None:
        """Clear a fault. Returns the joints to begin from, or None when the arms are not fit to move."""

    def stop(self) -> None:
        """Leave the arms in a safe state and close the connection."""


class SimArms:
    """The arms of the MuJoCo scene, driven through its servo model."""

    limits = None
    fault = None

    def __init__(self, cfg, model, data, arms):
        self.cfg, self.model, self.data, self.arms = cfg, model, data, arms
        self.substeps = cfg.timing.physics_hz // cfg.timing.control_hz
        self.kv_kp = {n: -model.actuator_biasprm[a.act, 2] / model.actuator_gainprm[a.act, 0] for n, a in arms.items()}
        self.friction_kp = {n: model.dof_frictionloss[a.v] / model.actuator_gainprm[a.act, 0] for n, a in arms.items()}

    def start(self) -> None:
        return None

    def send(self, commands: dict[str, ArmCommand]) -> None:
        for name, command in commands.items():
            arm, ctrl = self.arms[name], command.q.copy()
            if self.cfg.scene.velocity_feedforward:
                ctrl += self.kv_kp[name] * command.qd
            if self.cfg.scene.friction_band > 0:
                error = command.q - self.data.qpos[arm.q]
                ctrl += self.friction_kp[name] * np.clip(error / self.cfg.scene.friction_band, -1, 1)
            low, high = self.model.actuator_ctrlrange[arm.act].T
            self.data.ctrl[arm.act] = np.clip(ctrl, low, high)
            self.data.ctrl[arm.gripper_act] = GRIPPER_MAX * (1 - command.gripper)

    def advance(self) -> None:
        mujoco.mj_step(self.model, self.data, self.substeps)
        mujoco.mj_kinematics(self.model, self.data)  # mj_step leaves body poses one step behind the joints

    def hold(self, reason: str) -> None:
        pass

    def resume(self) -> None:
        return None

    def stop(self) -> None:
        pass
