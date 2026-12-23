"""Inverse kinematics for both arms in one QP, so that they can avoid each other."""

import mink
import mujoco
import numpy as np

from .protocol import Pose, from_rotvec, quat_conj, quat_mul, rotvec
from .scene import ARMS, JOINT_SPEED, ArmIndex, build_model, home_qpos

HOLD_COST = 100.0  # damping that keeps an idle arm still while the other one moves
ARM_LENGTH = 0.4  # typical lever arm from a joint to the fingertip [m]
BLOCKERS = ("other arm", "own arm", "own base", "platform", "bin", "table")  # what can hold an arm back, first the one to tell
ANGLE_LENGTH = 0.2  # metres per radian when mixing translation and rotation in the singularity measure


def stopping_speed(room, brake: float, rate: float = 30.0):
    """Highest speed that still stops within `room`: constant braking, then a soft landing without a last jerk."""
    room = np.maximum(room, 0)
    landing = brake / rate**2
    return np.where(room < landing, rate * room, np.sqrt(2 * brake * np.maximum(room - landing / 2, 0)))


class AccelerationLimit(mink.Limit):
    """Bounds the change of joint velocity per tick, and the speed from which each joint can still stop in time."""

    def __init__(self, model, dofs: np.ndarray, qpos: np.ndarray, joints: np.ndarray, limit: float):
        self.dofs, self.qpos, self.limit = dofs, qpos, limit
        self.low, self.high = model.jnt_range[joints].T
        eye = np.eye(model.nv)[dofs]
        self.matrix = np.vstack([eye, -eye])
        self.last = np.zeros(len(dofs))
        self.widen = 1.0  # factor on the limit for a tick in which it cannot be met

    def compute_qp_inequalities(self, configuration, dt: float) -> mink.Constraint:
        q, step = configuration.q[self.qpos], self.widen * self.limit * dt
        # one tick of travel is kept in hand because the speed is only corrected on the next tick
        up = stopping_speed(self.high - q - np.maximum(self.last, 0) * dt, self.limit)
        down = stopping_speed(q - self.low + np.minimum(self.last, 0) * dt, self.limit)
        upper = np.maximum(np.minimum(self.last + step, up), self.last - step)
        lower = np.minimum(np.maximum(self.last - step, -down), self.last + step)
        return mink.Constraint(self.matrix, np.concatenate([upper, -lower]) * dt)


class AvoidanceLimit(mink.CollisionAvoidanceLimit):
    """Keeps pairs of shapes apart, and tells which of them held the motion back."""

    def __init__(self, model, groups: dict[tuple, tuple], fingers: np.ndarray, **settings):
        """`groups` maps (obstacle label, arms it concerns) to (shapes, shapes)."""
        super().__init__(model, list(groups.values()), **settings)
        self.fingers = fingers
        self.owner = []
        for a, b in self.geom_id_pairs:
            self.owner.append(next(k for k, (x, y) in groups.items() if (a in x and b in y) or (b in x and a in y)))
        self.rows, self.matrix, self.bound = np.zeros(0, int), None, None

    def compute_qp_inequalities(self, configuration, dt: float) -> mink.Constraint:
        full = super().compute_qp_inequalities(configuration, dt)
        full.G[:, self.fingers] = 0  # the IK does not move the fingers, so they must not count as a way out
        self.rows = np.flatnonzero(np.isfinite(full.h))  # pairs out of range need no row in the QP
        self.matrix, self.bound = full.G[self.rows], full.h[self.rows]
        return mink.Constraint(self.matrix, self.bound)

    def active(self, step: np.ndarray) -> list[tuple]:
        """(label, arms) of the pairs whose allowed approach was used up by this joint step."""
        if not len(self.rows):
            return []
        return [self.owner[i] for i in self.rows[self.matrix @ step > self.bound - 1e-7]]


class BimanualIK:
    """Integrates its own commanded configuration, so sensor noise never feeds back into the command."""

    def __init__(self, cfg, limits=None):
        """`limits` narrows the joint ranges and speeds of the model to those of real arms (arms.ArmLimits)."""
        c = self.cfg = cfg.ik
        self.dt = 1.0 / cfg.timing.control_hz
        self.model = build_model(cfg, objects=False)
        self.arms = {name: ArmIndex(self.model, name) for name in ARMS}
        for arm in self.arms.values():
            for i in range(1, 7):
                joint = self.model.joint(f"{arm.name}_joint{i}")
                if limits:
                    joint.range = [max(joint.range[0], limits.low[i - 1]), min(joint.range[1], limits.high[i - 1])]
                joint.range += [c.limit_margin, -c.limit_margin]
            for i in (7, 8):  # fingers follow the trigger, not the IK
                self.model.joint(f"{arm.name}_joint{i}").range = [-1, 1]
        self.home = home_qpos(self.model, cfg)
        self.configuration = mink.Configuration(self.model)
        self.configuration.update(self.home)
        self.frame = {
            name: mink.FrameTask(f"{name}_tcp", "site", c.position_cost, c.orientation_cost, lm_damping=1e-3)
            for name in ARMS
        }
        self.posture = mink.PostureTask(self.model, np.zeros(self.model.nv))
        self.posture.set_target(self.home)
        self.damp = mink.DampingTask(self.model, np.full(self.model.nv, HOLD_COST))
        self.steady = mink.PostureTask(self.model, np.zeros(self.model.nv))  # pulls towards the last joint velocity
        self.steady.set_cost(np.where(np.isin(np.arange(self.model.nv), [a.v for a in self.arms.values()]), c.smooth_cost, 0.0))
        self.top_speed = JOINT_SPEED * c.velocity_scale
        if limits:
            self.top_speed = np.minimum(self.top_speed, limits.speed)
        speeds = {f"{n}_joint{i + 1}": self.top_speed[i] for n in ARMS for i in range(6)}
        joints = np.array([self.model.joint(name).id for name in speeds])
        self.acceleration = AccelerationLimit(
            self.model, self.model.jnt_dofadr[joints], self.model.jnt_qposadr[joints], joints, c.max_acceleration
        )
        self.hard_limits = [
            mink.ConfigurationLimit(self.model),
            mink.VelocityLimit(self.model, speeds),
        ]
        self.avoidance = self._collision_limits()
        self.hard_limits += self.avoidance
        self.blocked: dict[str, str | None] = dict.fromkeys(ARMS)  # obstacle that held each arm back in the last step
        self.jac = np.zeros((6, self.model.nv))
        self.sigma = {name: 1.0 for name in ARMS}
        self.velocity = np.zeros(self.model.nv)
        self.last_target: dict[str, Pose | None] = dict.fromkeys(ARMS)
        self.last_ee: dict[str, Pose | None] = dict.fromkeys(ARMS)
        self.measure()

    def _geoms(self, arm: str, links) -> list[int]:
        """Shapes that cover the drawn links. The finger pads are left out: they lie inside the finger shapes."""
        m, bodies = self.model, {self.model.body(f"{arm}_{link}").id for link in links}
        mesh = mujoco.mjtGeom.mjGEOM_MESH
        return [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and m.geom_contype[g] and m.geom_type[g] == mesh]

    def _collision_limits(self) -> list:
        c, m, table = self.cfg, self.model, [self.model.geom("table").id]
        fingers, wrist, base = ("link7", "link8"), ("link4", "link5", "link6"), ("base_link", "link1")
        outer = {a: self._geoms(a, ("link2", "link3", *wrist, *fingers)) for a in ARMS}
        links, tips = {("other arm", ARMS): (outer["left"], outer["right"])}, {}
        for a, other in zip(ARMS, reversed(ARMS)):
            tail = self._geoms(a, ("link3", *wrist, *fingers))
            pedestal = {n: [m.geom(f"{n}_pedestal").id] for n in ARMS}
            links["other arm", (a,)] = tail, self._geoms(other, base) + pedestal[other]
            links["own arm", (a,)] = self._geoms(a, (*wrist, *fingers)), self._geoms(a, (*base, "link2"))
            links["own base", (a,)] = tail, pedestal[a]
            links["table", (a,)] = self._geoms(a, ("link2", "link3", *wrist)), table
            tips["table", (a,)] = self._geoms(a, fingers), table
            for name in ("bin", "platform"):  # the fingers may touch these, the task needs it
                parts = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == name]
                if parts:
                    links[name, (a,)] = self._geoms(a, ("link3", *wrist)), parts
        return [
            AvoidanceLimit(
                m, pairs, np.concatenate([a.finger_v for a in self.arms.values()]), gain=rate * self.dt, minimum_distance_from_collisions=gap,
                collision_detection_distance=c.collision_detection,
            )
            for pairs, gap, rate in (
                (links, c.collision_distance, c.approach_rate), (tips, c.finger_table_distance, c.table_approach_rate)
            )
        ]

    def ee(self, name: str) -> Pose:
        data, site = self.configuration.data, self.arms[name].site
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, data.site_xmat[site])
        return Pose(data.site_xpos[site].copy(), quat)

    def q(self, name: str) -> np.ndarray:
        return self.configuration.q[self.arms[name].q]

    def qd(self, name: str) -> np.ndarray:
        return self.velocity[self.arms[name].v]

    def begin_at(self, joints: dict[str, np.ndarray]) -> None:
        """Restart the command, at rest, from these joint angles."""
        q = self.configuration.q.copy()
        for name, arm in self.arms.items():
            q[arm.q] = np.clip(joints[name], *self.model.jnt_range[[self.model.joint(f"{name}_joint{i}").id for i in range(1, 7)]].T)
        self.configuration.update(q)
        self.velocity = np.zeros(self.model.nv)
        self.acceleration.last = np.zeros(len(self.acceleration.dofs))
        self.last_target, self.last_ee = dict.fromkeys(ARMS), dict.fromkeys(ARMS)
        self.measure()

    def speed_share(self, name: str) -> float:
        """Fastest joint of the arm, as a share of its allowed speed."""
        return float((np.abs(self.qd(name)) / self.top_speed).max())

    def at_limit(self, name: str, eps: float) -> np.ndarray:
        q = self.q(name)
        low, high = self.model.jnt_range[[self.model.joint(f"{name}_joint{i}").id for i in range(1, 7)]].T
        return (q - low < eps) | (high - q < eps)

    def measure(self) -> None:
        """Smallest singular value of each arm's Jacobian: near 0 means a singular pose."""
        for name, arm in self.arms.items():
            mujoco.mj_jacSite(self.model, self.configuration.data, self.jac[:3], self.jac[3:], arm.site)
            jac = self.jac[:, arm.v]
            jac[3:] *= ANGLE_LENGTH
            self.sigma[name] = float(np.linalg.svd(jac, compute_uv=False)[-1])

    def _braking_step(self, name: str, target: Pose, dt: float) -> Pose:
        """Pose to ask for in this tick: move with the target, and close the remaining gap only as fast as the arm can brake.

        Without this the acceleration limit makes the arm overshoot and swing around the target. The motion is blended
        with that of the last tick, because the target changes its speed in steps at every headset pose.
        """
        c, now = self.cfg, self.ee(name)
        last, before = self.last_target[name] or target, self.last_ee[name] or now
        self.last_target[name], self.last_ee[name] = target, now
        turned = lambda a, b: rotvec(quat_mul(a.quat, quat_conj(b.quat)))

        def close(gap: np.ndarray, moved: np.ndarray, done: np.ndarray, brake: float) -> np.ndarray:
            rest = gap - moved
            size = max(np.linalg.norm(rest), 1e-12)
            wanted = moved + rest * min(1.0, stopping_speed(size, brake, c.close_rate) * dt / size)
            return done + (wanted - done) * dt / (c.blend_s + dt)

        brake = c.brake_share * c.max_acceleration
        move = close(target.pos - now.pos, target.pos - last.pos, now.pos - before.pos, brake * ARM_LENGTH)
        turn = close(turned(target, now), turned(target, last), turned(now, before), brake)
        return Pose(now.pos + move, quat_mul(from_rotvec(turn), now.quat))

    def step(self, targets: dict[str, Pose], gripper: dict[str, float], dt: float, posture: dict | None = None) -> bool:
        """One tick. `targets` moves arms to a pose, `posture` to joint angles; other arms hold still.

        The fingers count as open whatever `gripper` says, so that opening them can never push them into something.
        """
        c, tasks = self.cfg, []
        damp, post = np.full(self.model.nv, HOLD_COST), np.zeros(self.model.nv)
        goal = self.home.copy()
        for name, arm in self.arms.items():
            if name in targets:
                target = self._braking_step(name, targets[name], dt)
                self.frame[name].set_target(mink.SE3(np.concatenate([target.quat, target.pos])))
                tasks.append(self.frame[name])
                closeness = max(0.0, 1 - self.sigma[name] / c.singular_threshold)
                damp[arm.v] = c.singular_damping * closeness**2
                post[arm.v] = c.posture_cost
                continue
            self.last_target[name] = self.last_ee[name] = None
            if posture and name in posture:
                goal[arm.q] = posture[name]
                damp[arm.v], post[arm.v] = 0.0, 1.0
        self.posture.set_target(goal)
        self.posture.set_cost(post)
        self.damp.set_cost(damp)
        self.steady.set_target(self.configuration.q + self.velocity * dt)
        tasks += [self.posture, self.damp, self.steady]
        # avoiding a collision or a joint limit matters more than smoothness
        for self.acceleration.widen in (1, 1.5, 2, 3, 5):
            v = self._solve(tasks, dt, [*self.hard_limits, self.acceleration])
            if v is not None:
                break
        else:
            v = self._solve(tasks, dt, self.hard_limits)
        ok = v is not None
        if not ok:
            v = np.zeros(self.model.nv)
        for name, arm in self.arms.items():
            v[arm.finger_v] = 0.0
            idle = name not in targets and not (posture and name in posture)
            if idle and np.abs(v[arm.v]).max() < 1e-2:
                v[arm.v] = 0.0
        self.blocked = dict.fromkeys(ARMS)
        for label, sides in (hit for limit in self.avoidance for hit in limit.active(v * dt)) if ok else ():
            for name in sides:
                if name in targets or (posture and name in posture):
                    self.blocked[name] = min(label, self.blocked[name] or label, key=BLOCKERS.index)
        self.acceleration.last = v[self.acceleration.dofs]
        self.velocity = v
        self.configuration.integrate_inplace(v, dt)
        self.measure()
        return ok

    def _solve(self, tasks: list, dt: float, limits: list) -> np.ndarray | None:
        try:
            v = mink.solve_ik(self.configuration, tasks, dt, "daqp", damping=self.cfg.damping, limits=limits)
        except mink.MinkError:
            return None
        return v if np.isfinite(v).all() else None


def pose_error(a: Pose, b: Pose) -> tuple[float, float]:
    """Distance [m] and angle [rad] between two poses."""
    return float(np.linalg.norm(a.pos - b.pos)), float(np.linalg.norm(rotvec(quat_mul(a.quat, quat_conj(b.quat)))))
