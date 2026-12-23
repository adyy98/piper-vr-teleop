"""Control core: controller frames in, joint commands and simulation steps out. No I/O and no clock."""

import mujoco
import numpy as np

from .arms import ArmCommand, SimArms
from .assist import GraspHelp, opening_of
from .ik import BimanualIK
from .mapping import ClutchMapper
from .protocol import Pose, XRFrame, quat_mul, yaw_quat
from .safety import State, Supervisor
from .scene import ARMS, GRIPPER_MAX, ArmIndex, build_model, home_qpos, touch_groups
from .tasks import TASKS

OPEN_GAP = 0.004  # a gripper this close to fully open counts as open [m]
REST_SPEED, REST_S = 0.03, 0.1  # arms slower than this [rad/s] for this long [s] are at rest


class TeleopCore:
    def __init__(self, cfg, backend=SimArms):
        """`backend` builds the arms that carry out the commands; see arms.ArmBackend."""
        self.cfg = cfg
        self.dt = 1.0 / cfg.timing.control_hz
        self.model = build_model(cfg)
        self.data = mujoco.MjData(self.model)
        self.arms = {name: ArmIndex(self.model, name) for name in ARMS}
        self.touch_groups = touch_groups(self.model)
        self.backend = backend(cfg, self.model, self.data, self.arms)
        self.ik = BimanualIK(cfg, self.backend.limits)
        self.supervisor = Supervisor(cfg)
        self.task = TASKS[cfg.scene.task]
        self.help = GraspHelp(cfg, self.task)
        self.goal: dict[str, Pose | None] = dict.fromkeys(ARMS)  # what the IK follows: the mapped hand plus grasp help
        self.rng = np.random.default_rng(cfg.scene.seed if cfg.scene.seed >= 0 else None)
        self.maps = {name: ClutchMapper(cfg) for name in ARMS}
        self.slip = {n: False for n in ARMS}
        self.unreachable = {n: False for n in ARMS}
        self.miss_time = {n: 0.0 for n in ARMS}
        self.speed = {n: 0.0 for n in ARMS}  # recent fingertip speed, commanded or measured, whichever is higher
        self.last_ee = {n: np.zeros(6) for n in ARMS}
        self.ik_ok = True
        self.reset_q, self.reset_time, self.rest_time = None, 0.0, 0.0
        self.data.qpos[:] = home_qpos(self.model, cfg)
        self._apply()
        self.reset_objects()
        self._forget_speed()

    def _forget_speed(self) -> None:
        for name in ARMS:
            self._update_speed(name)
            self.speed[name] = 0.0

    def start(self) -> None:
        """Bring the arms up. The command begins where real arms are found."""
        joints = self.backend.start()
        self._begin_at(joints)
        if joints is not None:
            for name, mapper in self.maps.items():
                mapper.gripper = float(np.clip(1 - self.opening(name) / (2 * GRIPPER_MAX), 0, 1))

    def _begin_at(self, joints: dict | None) -> None:
        if joints is not None:
            self.ik.begin_at(joints)
            self._forget_speed()

    def ee_measured(self, name: str) -> Pose:
        site, quat = self.arms[name].site, np.empty(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[site])
        return Pose(self.data.site_xpos[site].copy(), quat)

    def opening(self, name: str) -> float:
        """Measured distance between the fingers [m]."""
        first, second = self.data.qpos[self.arms[name].finger_q]
        return float(first - second)

    def touching(self) -> tuple[bool, bool]:
        """Whether the arms touch each other, and whether one touches the table, in the last physics step."""
        pairs = self.touch_groups[self.data.contact.geom].sum(axis=1)
        return bool((pairs == 3).any()), bool((pairs > 4).any())

    def command(self, frame: XRFrame | None, now: float) -> frozenset:
        """Decide and send the joint commands for this tick. Returns newly pressed buttons."""
        sup = self.supervisor
        pressed = sup.update(frame, now)
        if self.backend.fault:
            start = self.backend.resume() if "arm" in pressed else None
            if start is None:
                sup.fail(self.backend.fault)
            self._begin_at(start)
        if "assist" in pressed:
            self.help.next_mode()
        targets, posture, bodies = {}, None, self.object_poses()
        for name, mapper in self.maps.items():
            self._update_speed(name)
            self.slip[name], self.goal[name] = False, None
            self.help.sense(name, self.ee_measured(name), self.opening(name), opening_of(mapper.gripper), bodies, self.dt)
            if not sup.held[name]:
                if mapper.engaged:
                    mapper.release()
                    self.help.release(name)
                continue
            hand = frame.hands[name]
            if not mapper.engaged:
                mapper.engage(hand, self.ik.ee(name), sup.yaw, sup.scale, frame.t_client)
            elif hand.tracked:  # a short tracking gap holds the last target
                self.slip[name] = mapper.update(
                    hand, frame.t_client, now - frame.t_recv, self.ik.ee(name), self.ee_measured(name), self.speed[name]
                )
            targets[name] = self.goal[name] = self.help.correct(name, mapper.target, mapper.gripper > 0.5, self.dt)
        if sup.state == State.RESETTING:
            posture = self._reset_reference()
        else:
            self.reset_q = None
        self.ik_ok = self.ik.step(targets, {n: m.gripper for n, m in self.maps.items()}, self.dt, posture)
        for name in ARMS:
            miss = np.linalg.norm(targets[name].pos - self.ik.ee(name).pos) if name in targets else 0.0
            # a big gap while the arm still runs at full speed is lag, not a reach problem
            missing = miss > self.cfg.metrics.unreachable_m and self.ik.speed_share(name) < 0.95
            self.miss_time[name] = self.miss_time[name] + self.dt if missing else 0.0
            self.unreachable[name] = self.miss_time[name] > 0.1
        error = max(np.abs(self.ik.q(n) - self.data.qpos[a.q]).max() for n, a in self.arms.items())
        if sup.check_arms(error, self.ik_ok, self.dt):
            self.backend.hold(sup.reason)  # a blocked arm must not keep pressing towards its command
        self._apply()
        return pressed

    def _update_speed(self, name: str) -> None:
        now = np.concatenate([self.ik.ee(name).pos, self.ee_measured(name).pos])
        step = (now - self.last_ee[name]).reshape(2, 3)
        self.last_ee[name] = now
        # decays over about 0.1 s, the time the arm needs to settle after a stop
        self.speed[name] = max(float(np.linalg.norm(step, axis=1).max()) / self.dt, 0.92 * self.speed[name])

    def _reset_reference(self) -> dict:
        """Joint ramp to home. The IK follows it, so collision limits stay active."""
        home, speed = np.array(self.cfg.scene.home), self.cfg.safety.reset_speed
        if self.reset_q is None:
            self.reset_q = {n: self.ik.q(n).copy() for n in ARMS}
            self.reset_time = self.rest_time = 0.0
        self.reset_time += self.dt
        for q in self.reset_q.values():
            gap = home - q
            q += gap * min(1.0, speed * self.dt / max(np.abs(gap).max(), 1e-9))
        if all(np.abs(self.ik.q(n) - home).max() < 0.01 for n in ARMS) and (not self.supervisor.scene or self._scene_ready()):
            self.supervisor.reset_done(True)
        elif self.reset_time > self.cfg.safety.reset_timeout_s:
            self.supervisor.reset_done(False)
        return self.reset_q

    def _scene_ready(self) -> bool:
        """Commanded home: open the grippers, and put the objects back once nothing is held and the real arms rest.

        They may rest short of home, when a tray caught between both hands keeps them together.
        """
        for mapper in self.maps.values():
            mapper.gripper = 0.0
        rest = all(
            self.opening(n) > 2 * GRIPPER_MAX - OPEN_GAP and np.abs(self.data.qvel[a.v]).max() < REST_SPEED
            for n, a in self.arms.items()
        )
        self.rest_time = self.rest_time + self.dt if rest else 0.0
        if self.rest_time < REST_S:
            return False
        self.reset_objects()
        return True

    def _apply(self) -> None:
        self.backend.send({n: ArmCommand(self.ik.q(n), self.ik.qd(n), self.maps[n].gripper) for n in ARMS})

    def simulate(self) -> None:
        self.backend.advance()

    def reset_objects(self, starts: dict | None = None) -> None:
        """Put the objects back: at `starts` {name: (position, quaternion)}, or around their usual place."""
        c, shift, turn = self.cfg.scene, np.zeros(3), np.array([1.0, 0, 0, 0])
        for i, name in enumerate(self.task.objects):
            joint = self.model.joint(name)
            q, v = joint.qposadr[0], joint.dofadr[0]
            pos, quat = self.model.qpos0[q : q + 3].copy(), self.model.qpos0[q + 3 : q + 7].copy()
            if starts:
                pos, quat = (np.asarray(x, float) for x in starts[name])
            else:
                if i == 0 or c.task == "cubes":  # the block travels with its tray
                    shift[:2] = self.rng.uniform(-c.randomize, c.randomize, 2)
                    turn = yaw_quat(self.rng.uniform(-c.randomize_yaw, c.randomize_yaw))
                pos, quat = pos + shift, quat_mul(turn, quat)
            self.data.qpos[q : q + 7] = [*pos, *quat]
            self.data.qvel[v : v + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def object_poses(self) -> dict:
        d = self.data
        return {n: (d.body(n).xpos.copy(), d.body(n).xquat.copy()) for n in (*self.task.objects, *self.task.fixed)}

    def success(self) -> bool:
        return self.task.success(self.object_poses())
