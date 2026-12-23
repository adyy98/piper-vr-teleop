"""Pose client without a headset: a scripted operator or a recorded session, over the headset interface."""

import argparse
import asyncio
import itertools
import json
import sys
import time
from pathlib import Path

import aiohttp
import numpy as np

from .protocol import (
    Pose,
    from_rotvec,
    head_yaw,
    parse_frame,
    quat_conj,
    quat_mul,
    rotate,
    rotvec,
    to_webxr,
    yaw_quat,
)
from .tasks import PLATFORM_HALF, TASKS

SIDES = ("left", "right")
OUTWARD = {"left": 1.0, "right": -1.0}
TRAJECTORIES = ("circle", "pick_place", "tray", "fast", "limits")
TASK_OF = {"pick_place": "cubes", "tray": "tray"}  # scene.task that a trajectory needs
FAULTS = ("delay", "jitter", "drop", "freeze", "track_loss", "jump")
TAP_S = 0.12  # length of a button tap
CARRY_Z = 0.11  # fingertip height when carrying a cube [m]
RELEASE_Z = 0.055  # fingertip height when letting go over the bin [m]
MAX_SPEED = 0.33  # peak hand speed in pick_place [m/s]
TRAY_SPEED = 0.25  # peak hand speed with the tray, so that the block does not slide [m/s]
TRAY_LIFT = 0.10  # height of the tray above its start while it is carried [m]
SLOTS = {"red_cube": -0.05, "blue_cube": 0.005}  # x offset in the bin, so the cubes do not stack


class OperatorError(RuntimeError):
    pass


def parse_faults(faults: dict | str | None) -> dict:
    if isinstance(faults, str):
        faults = dict(item.split("=", 1) for item in faults.split(",") if item)
    faults = {k.strip(): float(v) for k, v in (faults or {}).items()}
    if unknown := set(faults) - set(FAULTS):
        raise ValueError(f"unknown fault {sorted(unknown)}; choose from {FAULTS}")
    if any(v < 0 for v in faults.values()) or faults.get("drop", 0) >= 1:
        raise ValueError("fault values must be positive, and drop below 1")
    return faults


class Faults:
    """One-shot faults (freeze, track_loss, jump) fire one at a time, in the middle of a motion."""

    def __init__(self, spec: dict | str | None = None):
        self.spec = parse_faults(spec)
        self.pending = [k for k in ("freeze", "track_loss", "jump") if self.spec.get(k)]
        self.fired: list[str] = []
        self.frozen_until = self.lost_until = -np.inf
        self.side, self.offset = "right", np.zeros(3)

    def fire(self, now: float, side: str) -> None:
        if not self.pending:
            return
        kind = self.pending.pop(0)
        self.fired.append(kind)
        if kind == "freeze":
            self.frozen_until = now + self.spec[kind]
        elif kind == "track_loss":
            self.side, self.lost_until = side, now + self.spec[kind]
        else:
            self.side, self.offset = side, np.array([0, self.spec[kind], 0])  # WebXR up

    def frozen(self, now: float) -> bool:
        return now < self.frozen_until

    def lost(self, now: float) -> bool:
        return now < self.lost_until

    def apply(self, msg: dict, now: float) -> dict:
        hand = msg["hands"].get(self.side)
        if not hand or not hand.get("tracked"):
            return msg
        if self.lost(now):
            hand = {"tracked": False}
        elif self.offset.any():
            hand = {**hand, "p": (np.array(hand["p"]) + self.offset).tolist()}
        return {**msg, "hands": {**msg["hands"], self.side: hand}}


def min_jerk(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x**3 * (10 - 15 * x + 6 * x * x)


def ramped(t: float, length: float, ramp: float = 1.0) -> float:
    """Path parameter at time t: unit speed with a smooth start and stop. Takes length + ramp seconds."""
    ramp = min(ramp, length)
    if ramp <= 0:
        return length

    def start(x):
        return (x - ramp / np.pi * np.sin(np.pi * x / ramp)) / 2 if x < ramp else x - ramp / 2

    return min(start(t), length) if t < (length + ramp) / 2 else length - start(max(length + ramp - t, 0.0))


def _circle(side):
    w = 2 * np.pi / 4.0
    return lambda s: (0.06 * np.array([0, OUTWARD[side] * (1 - np.cos(w * s)), np.sin(w * s)]), np.zeros(3))


def _fast(side, length=12.0):
    axis = np.array([0.25, OUTWARD[side] * 0.9, 0.36])

    def path(s):
        phase = 2 * np.pi * (0.5 * s + 0.75 * s * s / length)  # 0.5 Hz rising to 2 Hz
        amplitude = 0.12 - 0.02 * s / length
        return amplitude * np.sin(phase) * axis, np.array([0, 0, 0.5 * np.sin(phase)])

    return path


def _limits_points():
    """Hand offsets (forward, outward, up) and turns (pitch, yaw), each one well past what the arm can do."""
    return np.array(
        [
            [0, 0, 0, 0, 0],
            [0.45, 0, 0.10, 0, 0],
            [0, 0, 0, 0, 0],
            [0.10, 0.45, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [-0.15, 0, 0.30, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 1.6, 0],
            [0, 0, 0, -1.6, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 2.4],
            [0, 0, 0, 0, 0],
        ],
        float,
    )


def _limits(side):
    points = _limits_points()
    times = _limits_times()

    def path(s):
        i = int(np.clip(np.searchsorted(times, s, side="right") - 1, 0, len(points) - 2))
        x = points[i] + (points[i + 1] - points[i]) * min_jerk((s - times[i]) / (times[i + 1] - times[i]))
        return np.array([x[0], OUTWARD[side] * x[1], x[2]]), np.array([0, x[3], OUTWARD[side] * x[4]])

    return path


def _limits_times():
    d = np.diff(_limits_points(), axis=0)
    seconds = np.maximum(
        1.875 * np.linalg.norm(d[:, :3], axis=1) / 0.25, 1.875 * np.linalg.norm(d[:, 3:], axis=1) / 1.2
    )
    return np.concatenate([[0], np.cumsum(seconds)])


def _downward(tool_q: np.ndarray, square_to: np.ndarray) -> np.ndarray:
    """Gripper orientation pointing straight down, squared to an object, with the smallest turn."""
    x = rotate(square_to, np.array([1.0, 0, 0]))
    heading = np.arctan2(x[1], x[0])
    now = rotate(tool_q, np.array([1.0, 0, 0]))
    heading += np.round((np.arctan2(now[1], now[0]) - heading) / (np.pi / 2)) * np.pi / 2
    # half a turn about x points the tool z axis down, then the heading is set
    return quat_mul(yaw_quat(heading), np.array([0, 1.0, 0, 0]))


class Operator:
    """Scripted person, without clock or I/O: `step` turns the time and the latest state into a frame."""

    def __init__(
        self,
        name: str,
        *,
        rate=90,
        speed=1.0,
        record=False,
        heading_deg=20.0,
        aim_error=0.0,
        seed=0,
        home=None,
        faults=None,
    ):
        if name not in TRAJECTORIES:
            raise ValueError(
                f"unknown trajectory '{name}'; choose from {TRAJECTORIES} or a session.jsonl path"
            )
        self.name, self.rate, self.speed, self.record, self.home = name, rate, speed, record, home
        self.aim_error, self.rng = aim_error, np.random.default_rng([seed, 4])
        self.faults = faults or Faults()
        heading = yaw_quat(np.radians(heading_deg))
        self.head = Pose(np.array([0, 0, 1.6]), quat_mul(heading, from_rotvec(np.array([0, 0.5, 0]))))
        self.yaw = yaw_quat(head_yaw(self.head))
        self.rest = {
            s: Pose(
                self.head.pos + rotate(heading, np.array([0.35, OUTWARD[s] * 0.2, -0.5])),
                quat_mul(heading, from_rotvec(np.array([0.1 * OUTWARD[s], 0.6, 0]))),
            )
            for s in SIDES
        }
        self.hands = dict(self.rest)
        self.grip, self.grip_to = dict.fromkeys(SIDES, 0.0), dict.fromkeys(SIDES, 0.0)
        self.trigger, self.trigger_to = dict.fromkeys(SIDES, 0.0), dict.fromkeys(SIDES, 0.0)
        self.buttons: list[str] = []
        self.now, self.state, self.done = None, None, False
        self.log: list[tuple[float, str]] = []
        self.outcome = {"recoveries": 0, "clutch_ins": 0, "grasps": []}
        self.script = self._run()

    def offset(self, k: int) -> float:
        return k / self.rate

    def step(self, now: float, state: dict | None) -> dict | None:
        """Next frame, or None when the script has ended. Raises OperatorError when a wait times out."""
        dt = 0.0 if self.now is None else now - self.now
        self.start = now if self.now is None else self.start
        self.now, self.state = now, state
        try:
            next(self.script)
        except StopIteration:
            self.done = True
            return None
        for value, goal in ((self.grip, self.grip_to), (self.trigger, self.trigger_to)):
            for s in SIDES:
                value[s] += float(np.clip(goal[s] - value[s], -dt / 0.25, dt / 0.25))
        hands = {
            s: {"tracked": True, **to_webxr(self.hands[s]), "grip": self.grip[s], "trigger": self.trigger[s]}
            for s in SIDES
        }
        return {
            "type": "frame",
            "t": now,
            "head": to_webxr(self.head),
            "hands": hands,
            "buttons": list(self.buttons),
        }

    # Building blocks. Each is a generator that yields once per frame.

    def _note(self, text: str) -> None:
        self.log.append((round(self.now - self.start, 3), text))

    def _sleep(self, seconds: float):
        end = self.now + seconds
        while self.now < end:
            yield

    def _wait(self, condition, timeout: float, what: str):
        end = self.now + timeout
        while not (self.state and condition(self.state)):
            if self.now > end:
                raise OperatorError(f"timed out after {timeout:g} s waiting for {what}")
            yield

    def _settle(self, seconds: float = 0.25):
        """Long enough for the arm to stop and for a state message sent after that to arrive."""
        while self.faults.frozen(self.now):
            yield
        yield from self._sleep(
            seconds + 2 * (self.faults.spec.get("delay", 0) + self.faults.spec.get("jitter", 0))
        )

    def _tap(self, button: str, seconds: float = TAP_S):
        self.buttons = [button]
        yield from self._sleep(seconds)
        self.buttons = []
        yield from self._sleep(TAP_S)

    def _tcp(self, side: str) -> Pose:
        arm = self.state["arms"][side]
        return Pose(np.array(arm["p"], float), np.array(arm["q"], float))

    def _following(self, sides) -> bool:
        return self.state["state"] == "ready" and all(self.state["arms"][s]["engaged"] for s in sides)

    def _arm(self):
        """Press A, as many times as a person would try."""
        for _ in range(3):
            yield from self._wait(lambda s: s["state"] != "resetting", 12, "the arms to reach home")
            if self.state["state"] == "ready":  # A only sets the heading when it starts a session
                yield from self._tap("pause")
                yield from self._wait(lambda s: s["state"] != "ready", 3, "pause")
            yield from self._tap("arm")
            try:
                yield from self._wait(lambda s: s["state"] == "ready", 2, "state ready")
                return
            except OperatorError as e:
                self._note(str(e))
        raise OperatorError(f"could not start: state is '{self.state['state']}' ({self.state.get('reason')})")

    def _release(self, sides):
        for s in sides:
            self.grip_to[s] = 0.0
        yield from self._wait(
            lambda st: (
                not any(st["arms"][s]["engaged"] for s in sides) and not any(self.grip[s] for s in sides)
            ),
            5,
            "the clutch to open",
        )
        yield from self._sleep(0.1)

    def _engage(self, sides):
        """Squeeze with still hands, and do not move until the arm is following."""
        for _ in range(4):
            yield from self._release(sides)
            if self.state["state"] != "ready":
                yield from self._arm()
            for s in sides:
                self.grip_to[s] = 1.0
            try:
                yield from self._wait(lambda _: self._following(sides), 2, f"{' and '.join(sides)} to engage")
                self.outcome["clutch_ins"] += 1
                return
            except OperatorError as e:
                self._note(str(e))
        raise OperatorError(f"could not engage {' and '.join(sides)}")

    def _recover(self, sides):
        """Something let go of the arm: stop, open the grips, press A if asked to, squeeze again."""
        self.outcome["recoveries"] += 1
        self._note(f"stopped following: {self.state['state']} ({self.state.get('reason')})")
        yield from self._sleep(0.3)
        while self.faults.lost(self.now) or self.faults.frozen(self.now):
            yield
        yield from self._engage(sides)
        self._note("following again")

    def _play(self, paths: dict, parameter, seconds: float, main: bool):
        """Move the hands so that the grippers follow paths(s) = (offset, turn) in the robot frame.

        Returns the path parameter where the arm stopped following, or None when the motion completed.
        """
        anchor, scale, t0 = dict(self.hands), self.state["scale"], self.now
        while True:
            t = (self.now - t0) * self.speed
            for side, path in paths.items():
                move, turn = path(parameter(t))
                self.hands[side] = Pose(
                    anchor[side].pos + rotate(self.yaw, move) / scale,
                    quat_mul(from_rotvec(rotate(self.yaw, turn)), anchor[side].quat),
                )
            if not self._following(paths):
                return parameter(t)
            if main and t > 0.4 * seconds:
                main = False
                self.faults.fire(self.now, list(paths)[-1])
            if t >= seconds:
                break
            yield
        yield from self._settle()
        return None if self._following(paths) else parameter(seconds)

    def _follow(self, make_path, length: float):
        """Both hands trace a path. After an interruption the rest of the path is done from the new anchor."""
        s0 = 0.0
        while s0 is not None and length - s0 > 0.05:

            def resumed(side, s0=s0):
                path = make_path(side)
                p0, r0 = path(s0)
                q0 = quat_conj(from_rotvec(r0))

                def rest(x):
                    p, r = path(s0 + x)
                    return p - p0, rotvec(quat_mul(from_rotvec(r), q0))

                return rest

            left = length - s0
            ramp = min(1.0, left)
            stopped = yield from self._play(
                {s: resumed(s) for s in SIDES}, lambda t, n=left: ramped(t, n), left + ramp, main=True
            )
            if stopped is not None:
                yield from self._recover(SIDES)
            s0 = None if stopped is None else s0 + stopped

    def _goto(self, goals: dict, main=False, tolerance=0.004, speed=MAX_SPEED, moves=4):
        """Bring fingertips to {side: (position, quaternion)} together, correcting by eye like a person does."""
        done = 0
        while done < moves:
            if done and any(self.state["arms"][s].get("at_limit") for s in goals):
                return  # pulling harder does not help
            steps = {}
            for side, (pos, quat) in goals.items():
                tcp = self._tcp(side)
                steps[side] = pos - tcp.pos, rotvec(quat_mul(quat, quat_conj(tcp.quat)))
            distance = max(np.linalg.norm(move) for move, _ in steps.values())
            angle = max(np.linalg.norm(turn) for _, turn in steps.values())
            if distance < tolerance and angle < max(0.05, 7 * tolerance):
                return
            seconds = max(0.4, 1.875 * distance / speed, 1.875 * angle / 1.5)
            stopped = yield from self._play(
                {s: lambda m, move=move, turn=turn: (m * move, m * turn) for s, (move, turn) in steps.items()},
                lambda t, n=seconds: min_jerk(t / n),
                seconds,
                main,
            )
            if stopped is not None:
                yield from self._recover(list(goals))
            else:
                done, main = done + 1, False

    def _reclutch(self, side: str):
        """Open the clutch, bring the hand back to a comfortable place, and close it again."""
        yield from self._release([side])
        start, end = self.hands[side], self.rest[side]
        turn = rotvec(quat_mul(end.quat, quat_conj(start.quat)))
        t0, seconds = self.now, max(0.4, 1.875 * np.linalg.norm(end.pos - start.pos) / MAX_SPEED)
        while self.now - t0 < seconds:
            m = min_jerk((self.now - t0) / seconds)
            self.hands[side] = Pose(
                start.pos + m * (end.pos - start.pos), quat_mul(from_rotvec(m * turn), start.quat)
            )
            yield
        self.hands[side] = end
        yield from self._sleep(0.1)
        yield from self._engage([side])

    def _poses(self) -> dict:
        return {n: (np.array(o["p"], float), np.array(o["q"], float)) for n, o in self.state["objects"].items()}

    def _object(self, name: str) -> Pose:
        return Pose(*self._poses()[name])

    def _aim(self, side: str, pos, quat):
        """Go down to the object. With an aim error the person believes to be there, so there is no correction."""
        if not self.aim_error:
            yield from self._goto({side: (pos, quat)}, tolerance=0.003)
            return
        miss = self.rng.normal(size=3)
        miss *= self.aim_error / np.linalg.norm(miss)
        yield from self._goto({side: (pos + miss, quat)}, tolerance=0, moves=1)

    def _pick_place(self, side: str, cube: str):
        yield from self._engage([side])
        start = self._tcp(side)
        for attempt in range(3):
            obj = self._object(cube)
            down = _downward(self._tcp(side).quat, obj.quat)
            yield from self._goto({side: (obj.pos + [0, 0, 0.10], down)})
            yield from self._aim(side, obj.pos, down)
            self.trigger_to[side] = 1.0
            yield from self._sleep(0.6)
            yield from self._goto({side: (np.array([*obj.pos[:2], CARRY_Z]), down)}, tolerance=0.01)
            held = bool(self._object(cube).pos[2] > obj.pos[2] + 0.04)
            self.outcome["grasps"].append(held)
            if held:
                break
            self._note(f"{cube}: grasp {attempt + 1} failed")
            self.trigger_to[side] = 0.0
            yield from self._sleep(0.4)
        else:
            raise OperatorError(f"could not pick up {cube}")
        self._note(f"{cube}: picked")

        slot = self._object("bin").pos + [SLOTS[cube], 0, 0]
        down = _downward(self._tcp(side).quat, np.array([1.0, 0, 0, 0]))
        above, here = np.array([*slot[:2], CARRY_Z]), self._tcp(side).pos
        yield from self._goto({side: ((above + here) / 2, down)}, main=True, tolerance=0.02)
        yield from self._reclutch(side)
        yield from self._goto({side: (above, down)}, main=True)
        yield from self._goto({side: (np.array([*slot[:2], RELEASE_Z]), down)})
        self.trigger_to[side] = 0.0
        yield from self._sleep(0.5)
        yield from self._goto({side: (above, down)}, tolerance=0.02)
        yield from self._goto({side: (start.pos, start.quat)}, tolerance=0.02)
        yield from self._release([side])
        self._note(f"{cube}: placed")

    def _tray(self):
        """Both hands take the handles, carry the tray to the platform and let go together."""
        yield from self._engage(SIDES)
        start = {s: (self._tcp(s).pos, self._tcp(s).quat) for s in SIDES}
        handles = {s: np.array(TASKS["tray"].grasps[f"{s}_handle"].point, float) for s in SIDES}
        for attempt in range(3):
            tray = self._object("tray")
            back = quat_conj(tray.quat)
            local = {s: quat_mul(back, _downward(self._tcp(s).quat, tray.quat)) for s in SIDES}

            def hold(pos, quat, up=0.0, local=local):
                """Fingertip poses that belong to a tray pose."""
                return {
                    s: (pos + rotate(quat, handles[s]) + [0, 0, up], quat_mul(quat, local[s])) for s in SIDES
                }

            yield from self._goto(hold(tray.pos, tray.quat, 0.07))
            yield from self._goto(hold(tray.pos, tray.quat), tolerance=0.003, speed=TRAY_SPEED)
            self.trigger_to = dict.fromkeys(SIDES, 1.0)
            yield from self._sleep(0.6)
            yield from self._goto(
                hold(tray.pos + [0, 0, TRAY_LIFT], tray.quat), tolerance=0.01, speed=TRAY_SPEED
            )
            held = bool(self._object("tray").pos[2] > tray.pos[2] + 0.7 * TRAY_LIFT)
            self.outcome["grasps"].append(held)
            if held:
                break
            self._note(f"tray: grasp {attempt + 1} failed")
            self.trigger_to = dict.fromkeys(SIDES, 0.0)
            yield from self._sleep(0.4)
        else:
            raise OperatorError("could not lift the tray")
        self._note("tray: lifted")

        platform = self._object("platform")
        rest = np.array([*platform.pos[:2], tray.pos[2] + 2 * PLATFORM_HALF[2] + 0.002])
        over = np.array([*rest[:2], tray.pos[2] + TRAY_LIFT])
        yield from self._goto(hold(over, platform.quat), main=True, speed=TRAY_SPEED)
        yield from self._goto(hold(rest, platform.quat), speed=TRAY_SPEED)
        self.trigger_to = dict.fromkeys(SIDES, 0.0)
        yield from self._sleep(0.5)
        yield from self._goto(hold(rest, platform.quat, 0.07), tolerance=0.02)
        yield from self._goto(start, tolerance=0.02)
        yield from self._release(SIDES)
        self._note("tray: placed")

    def _record_button(self, on: bool):
        if on:
            for _ in range(10):  # the recorder refuses while its cameras are still starting
                yield from self._tap("record")
                try:
                    yield from self._wait(lambda s: s["rec"]["on"], 3, "recording to start")
                    return
                except OperatorError as e:
                    self._note(str(e))
            raise OperatorError("recording did not start")
        before = self.state["rec"]["episodes"]
        yield from self._tap("record")
        yield from self._wait(
            lambda s: (
                s["rec"].get("error")
                or (not s["rec"]["on"] and not s["rec"]["saving"] and s["rec"]["episodes"] > before)
            ),
            120,
            "the episode to be saved",
        )
        if self.state["rec"].get("error"):
            raise OperatorError(f"recording failed: {self.state['rec']['error']}")

    def _tidy(self):
        """Start from the home pose with the objects in their places, also after an earlier run."""
        if self.home and any(np.linalg.norm(self._tcp(s).pos - self.home[s]["p"]) > 0.03 for s in SIDES):
            yield from self._tap("pause", 1.2)
            yield from self._wait(lambda s: s["state"] == "idle", 12, "the arms to reach home")
        if self.name in TASK_OF:
            yield from self._tap("scene_reset")
            yield from self._settle(0.5)
            yield from self._wait(lambda s: s["state"] != "resetting", 12, "the objects to be put back")

    def _check_task(self) -> None:
        need = TASK_OF.get(self.name)
        if need and not set(TASKS[need].objects) <= set(self.state["objects"]):
            running = next(
                (n for n, t in TASKS.items() if set(t.objects) <= set(self.state["objects"])), "another task"
            )
            raise OperatorError(
                f"'{self.name}' needs a server started with --set scene.task={need}; this one runs {running}"
            )

    def _run(self):
        yield from self._wait(lambda s: True, 10, "the first state message")
        self._check_task()
        yield from self._sleep(0.3)
        yield from self._tidy()
        yield from self._arm()
        yield from self._settle(0.1)
        off = self.state["yaw"] - head_yaw(self.head)
        self.outcome["yaw_error_deg"] = round(float(np.degrees(np.arctan2(np.sin(off), np.cos(off)))), 3)
        if self.record:
            yield from self._record_button(True)

        if self.name == "pick_place":
            yield from self._pick_place("right", "red_cube")
            yield from self._pick_place("left", "blue_cube")
        elif self.name == "tray":
            yield from self._tray()
        else:
            make, length = {
                "circle": (_circle, 12.0),
                "fast": (_fast, 12.0),
                "limits": (_limits, _limits_times()[-1]),
            }[self.name]
            yield from self._engage(SIDES)
            yield from self._follow(make, length)
            yield from self._release(SIDES)

        yield from self._settle(0.5)
        if self.name in TASK_OF:
            self.outcome["success"] = bool(TASKS[TASK_OF[self.name]].success(self._poses()))
        if self.record:
            yield from self._record_button(False)
        yield from self._tap("pause")
        yield from self._wait(lambda s: s["state"] != "ready", 3, "pause")


def core_state(core, rec: dict | None = None) -> dict:
    """The part of the server's state message that the operator looks at."""
    sup, arms = core.supervisor, {}
    for s in SIDES:
        ee = core.ee_measured(s)
        arms[s] = {"engaged": sup.held[s], "p": ee.pos.tolist(), "q": ee.quat.tolist()}
    return {
        "type": "state",
        "state": sup.state.value,
        "reason": sup.reason,
        "yaw": sup.yaw,
        "scale": sup.scale,
        "arms": arms,
        "objects": {n: {"p": p.tolist(), "q": q.tolist()} for n, (p, q) in core.object_poses().items()},
        "rec": rec or {"on": False, "saving": False, "episodes": 0},
    }


def lockstep(op: Operator, core, limit_s: float = 90.0):
    """Operator and control core without a clock or a network. Yields the frame after every control tick."""
    state, frame = None, None
    op.home = op.home or {s: {"p": core.ee_measured(s).pos.tolist()} for s in SIDES}
    for tick in range(round(limit_s / core.dt)):
        now = tick * core.dt
        msg = op.step(now, state)
        if msg is None:
            return
        if not op.faults.frozen(now):
            frame = parse_frame(op.faults.apply({"seq": tick, **msg}, now), now)
        core.command(frame, now)
        core.simulate()
        state = core_state(core)
        yield frame
    raise OperatorError(f"the script did not end within {limit_s:g} s")


class Recorded:
    """Frames of a session.jsonl with their original spacing. Open loop: it does not react to the state."""

    def __init__(self, path: str | Path, *, speed=1.0, faults=None):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        if not rows:
            raise ValueError(f"{path} holds no frames")
        self.faults, self.done, self.log, self.outcome = faults or Faults(), False, [], {}
        self.frames, self.times = [r["msg"] for r in rows], [0.0]
        for a, b in itertools.pairwise(rows):
            gap = b["msg"]["t"] - a["msg"]["t"]
            if not 0 <= gap < 10:  # another client connected, so its clock is not comparable
                gap = max(b["t_recv"] - a["t_recv"], 0.0)
            self.times.append(self.times[-1] + gap / speed)
        n = len(self.faults.pending)
        self.fire_at = [self.times[-1] * (i + 1) / (n + 1) for i in range(n)]
        self.k = 0

    def offset(self, k: int) -> float:
        return self.times[min(k, len(self.times) - 1)]

    def step(self, now: float, state: dict | None) -> dict | None:
        if self.k >= len(self.frames):
            self.done = True
            return None
        msg = {**self.frames[self.k], "t": now}
        msg.pop("page", None)  # delays measured in the recorded session say nothing about this one
        if self.fire_at and self.times[self.k] >= self.fire_at[0]:
            self.fire_at.pop(0)
            held = [s for s in SIDES if (msg["hands"].get(s) or {}).get("grip", 0) > 0.5]
            self.faults.fire(now, held[-1] if held else "right")
        self.k += 1
        return msg


class DelayLine:
    """Holds messages for delay + jitter seconds. Order is kept, as on a TCP connection."""

    def __init__(self, deliver, delay: float, jitter: float, seed):
        self.deliver, self.delay, self.jitter = deliver, delay, jitter
        self.rng, self.queue, self.last = np.random.default_rng(seed), asyncio.Queue(), 0.0

    async def put(self, item) -> None:
        if not (self.delay or self.jitter):
            return await self.deliver(item)
        self.last = max(self.last, time.perf_counter() + self.delay + self.jitter * self.rng.random())
        self.queue.put_nowait((self.last, item))

    async def run(self) -> None:
        while True:
            due, item = await self.queue.get()
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
            await self.deliver(item)
            self.queue.task_done()


class Client:
    def __init__(self, ws, faults: Faults, seed: int, clock_offset: float):
        self.ws, self.faults, self.clock_offset = ws, faults, clock_offset
        delay, jitter = faults.spec.get("delay", 0.0), faults.spec.get("jitter", 0.0)
        self.up = DelayLine(self._send, delay, jitter, [seed, 1])
        self.down = DelayLine(self._handle, delay, jitter, [seed, 2])
        self.rng = np.random.default_rng([seed, 3])
        self.state, self.welcome, self.error = None, None, None
        self.greeted = asyncio.Event()
        self.sent = self.dropped = self.frozen = self.pings = 0

    async def _send(self, msg: dict) -> None:
        if not self.ws.closed:
            await self.ws.send_str(json.dumps(msg))

    async def _handle(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "ping":
            self.pings += 1
            pong = {"type": "pong", "t_server": msg["t_server"], "t": time.perf_counter() + self.clock_offset}
            await self.up.put(pong)
        elif kind == "state":
            self.state = msg
        elif kind == "welcome":
            self.welcome = msg
            self.greeted.set()
        elif kind == "rejected":
            self.error = f"rejected by the server: {msg.get('reason')}"
            self.greeted.set()

    async def receive(self) -> None:
        async for msg in self.ws:
            if msg.type == aiohttp.WSMsgType.TEXT:  # binary messages are camera previews
                while (wait := self.faults.frozen_until - time.perf_counter()) > 0:
                    await asyncio.sleep(wait)
                await self.down.put(json.loads(msg.data))
        self.error = self.error or "the server closed the connection"
        self.greeted.set()

    async def play(self, source) -> None:
        start, k, seq = time.perf_counter(), 0, 0
        while not self.error:
            due = start + source.offset(k)
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
            now = time.perf_counter()
            # a scripted hand is sampled at the real time, a recorded one keeps its own spacing
            now = now if isinstance(source, Operator) else due
            msg = source.step(now, self.state)
            if msg is None:
                return
            if isinstance(source, Operator):
                while start + source.offset(k + 1) < now:  # late: skip frames, do not send a burst
                    k += 1
            k += 1
            if self.faults.frozen(now):
                self.frozen += 1
                continue
            seq += 1
            msg = self.faults.apply({"seq": seq, **msg, "t": msg["t"] + self.clock_offset}, now)
            if self.rng.random() < self.faults.spec.get("drop", 0.0):
                self.dropped += 1
                continue
            await self.up.put(msg)
            self.sent += 1


async def _connect(session: aiohttp.ClientSession, url: str, timeout: float):
    end = time.perf_counter() + timeout
    while True:
        try:
            # the server certificate is self-signed
            return await session.ws_connect(url, ssl=False, max_msg_size=0)
        except aiohttp.ClientError:
            if time.perf_counter() > end:
                raise
            await asyncio.sleep(0.2)


async def run_replay(
    url,
    name,
    *,
    rate=90,
    faults=None,
    seed=0,
    speed=1.0,
    record=False,
    heading_deg=20.0,
    aim_error=0.0,
    clock_offset=0.0,
    connect_timeout=10.0,
) -> dict:
    """Play a trajectory or session.jsonl against a running server. Problems are reported in the result."""
    if rate <= 0 or speed <= 0:
        raise ValueError("rate and speed must be positive")
    if aim_error < 0:
        raise ValueError("the aim error must not be negative")
    faults, started = Faults(faults), time.perf_counter()
    options = {"rate": rate, "speed": speed, "record": record, "heading_deg": heading_deg}
    options |= {"aim_error": aim_error, "seed": seed}
    if name in TRAJECTORIES:
        source = Operator(name, faults=faults, **options)
    elif Path(name).is_file():
        source = Recorded(name, speed=speed, faults=faults)
    else:
        raise ValueError(f"'{name}' is neither a trajectory {TRAJECTORIES} nor a session file")
    client, error = None, None
    try:
        async with aiohttp.ClientSession() as session, await _connect(session, url, connect_timeout) as ws:
            client = Client(ws, faults, seed, clock_offset)
            tasks = [asyncio.create_task(c) for c in (client.up.run(), client.down.run(), client.receive())]
            try:
                await ws.send_str(
                    json.dumps({"type": "hello", "role": "pose", "name": f"replay:{Path(name).stem}"})
                )
                async with asyncio.timeout(5):
                    await client.greeted.wait()
                if client.welcome:
                    source.home = client.welcome.get("home")
                    await client.play(source)
                    async with asyncio.timeout(5):
                        await client.up.queue.join()
            finally:
                for task in tasks:
                    task.cancel()
                results = await asyncio.gather(*tasks, return_exceptions=True)
            error = next((repr(r) for r in results if isinstance(r, Exception)), None)
    except TimeoutError:
        error = "the server did not answer in time"
    except (OperatorError, aiohttp.ClientError, OSError) as e:
        error = str(e) or repr(e)
    error = (client and client.error) or error
    state = (client and client.state) or {}
    return {
        "name": str(name),
        "ok": error is None and source.done and source.outcome.get("success", True),
        "error": error,
        "duration_s": round(time.perf_counter() - started, 3),
        "frames_sent": client.sent if client else 0,
        "frames_dropped": client.dropped if client else 0,
        "frames_frozen": client.frozen if client else 0,
        "pings": client.pings if client else 0,
        "faults": faults.spec,
        "faults_fired": faults.fired,
        "faults_not_fired": faults.pending,
        **source.outcome,
        "log": source.log,
        "final_state": state.get("state"),
        "episodes": (state.get("rec") or {}).get("episodes"),
        "objects": state.get("objects"),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="piper-teleop replay", description=__doc__)
    p.add_argument("name", help=f"{', '.join(TRAJECTORIES)}, or the path of a session.jsonl")
    p.add_argument("--url", default="ws://localhost:8765/ws")
    p.add_argument("--rate", type=float, default=90, help="frames per second")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed of the motions")
    p.add_argument("--record", action="store_true", help="press the record button before and after")
    p.add_argument(
        "--faults", help='for example "delay=0.05,jitter=0.02,drop=0.1,freeze=1.0,track_loss=0.3,jump=0.5"'
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--heading-deg", type=float, default=20.0, help="direction the operator faces")
    p.add_argument(
        "--aim-error", type=float, default=0.0, help="pick_place: miss each cube by this much, at random [m]"
    )
    p.add_argument("--clock-offset", type=float, default=0.0, help="error added to the client clock [s]")
    args = vars(p.parse_args(argv))
    try:
        result = asyncio.run(run_replay(args.pop("url"), args.pop("name"), **args))
    except ValueError as e:
        p.error(str(e))
    print(json.dumps(result, indent=2))
    if result.get("error"):
        print(f"replay: {result['error']}", file=sys.stderr)
    return 0 if result["ok"] else 1
