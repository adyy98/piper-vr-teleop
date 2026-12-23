"""Makes many episodes from a few: moves recorded motions to new object positions and executes them again.

Every new motion runs through the control core, so limits, servo and physics apply as in live control.
Only episodes that complete the task are saved. The idea follows MimicGen (Mandlekar et al., 2023).
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import rows as dataset_row
from .camera import CONFIG_FILE, REPO_ID, CameraProcess, child_env
from .config import ConfigError, load_config
from .control import TeleopCore
from .dataset_check import ORIGIN_FILE
from .ik import pose_error
from .protocol import (
    Hand,
    Pose,
    XRFrame,
    from_rotvec,
    head_yaw,
    quat_conj,
    quat_mul,
    rotate,
    rotvec,
    yaw_quat,
)
from .quality import assess
from .safety import State
from .scene import ARMS, GRIPPER_MAX, build_model

LEAD_IN_S = 2.0  # unrecorded move from home to the first pose
SIM_GB, WRITER_GB, SPARE_GB = 0.85, 1.5, 2.0  # memory per process, and left for the rest of the computer
NOTE = (
    "Generated in simulation from the source episodes. wall_time is the clock of the simulated control loop, not a "
    "computer clock. Head poses are the source's. Controller poses, grips and triggers are computed so that the live "
    "mapping yields the new motion; clutch timing follows the source."
)


NEEDED = {
    "episode_index", "action", "action.ee_target", "observation.state", "observation.vr", "observation.vr_tracked", "engaged",
}  # fmt: skip


class SourceError(ValueError):
    pass


@dataclass
class Hold:
    """One object, from the first hand that takes it to the first that lets go."""

    body: str
    close: dict[str, int]  # frame per arm
    open: dict[str, int]
    lift: int
    place: int


@dataclass
class Source:
    episode: int
    pos: dict[str, np.ndarray]  # fingertip targets (N, 3)
    quat: dict[str, np.ndarray]
    grip: dict[str, np.ndarray]  # 0 open, 1 closed
    engaged: dict[str, np.ndarray]
    hand: dict[str, np.ndarray]  # recorded controller poses (N, 7), NaN while untracked
    head: np.ndarray
    starts: dict[str, tuple]  # object poses at the first frame
    holds: list[Hold]


# ---- reading the source ----


def read_sources(root: Path, cfg, task, episodes=None, warned=None) -> tuple[list[Source], dict[int, str]]:
    """Returns the usable episodes, and the reason for each one that is not. `warned` holds reasons known before."""
    import pyarrow.parquet as pq

    parts = [pq.read_table(f) for f in sorted((root / "data").rglob("*.parquet"))]
    present = {int(e) for table in parts for e in table["episode_index"].unique().to_pylist()}
    if missing := set(episodes or ()) - present:
        raise SourceError(f"no episode {', '.join(map(str, sorted(missing)))} in {root}")
    good, skipped = [], {}
    for table in parts:
        if absent := NEEDED - set(table.column_names):
            raise SourceError(f"{root} was not recorded by this pipeline; missing {', '.join(sorted(absent))}")
        cols = {k: np.array(table[k].to_pylist(), float) for k in table.column_names}
        for e in np.unique(cols["episode_index"]).astype(int):
            if episodes and e not in episodes:
                continue
            if warned and e in warned:
                skipped[int(e)] = warned[e]
                continue
            rows = {k: v[cols["episode_index"] == e] for k, v in cols.items()}
            try:
                good.append(parse_episode(int(e), rows, cfg, task))
            except SourceError as err:
                skipped[int(e)] = str(err)
    return sorted(good, key=lambda s: s.episode), skipped


def warned_episodes(root: Path) -> dict[int, str]:
    """Episodes that `piper-teleop quality` flags or rejects, with its reasons."""
    try:
        found = assess(root)["episodes"]
    except ValueError as e:
        raise SourceError(str(e)) from e
    return {e["episode"]: "; ".join(e["reject"] + e["warn"]) for e in found if e["reject"] or e["warn"]}


def parse_episode(episode: int, rows: dict, cfg, task) -> Source:
    target = rows["action.ee_target"].reshape(-1, 2, 7)
    grip = 1 - rows["action"].reshape(-1, 2, 7)[..., 6] / (2 * GRIPPER_MAX)
    opening = rows["observation.state"].reshape(-1, 2, 7)[..., 6]
    vr = rows["observation.vr"].reshape(-1, 3, 7).copy()
    vr[rows["observation.vr_tracked"] < 0.5] = np.nan
    if np.isnan(vr[0, 0]).any():
        raise SourceError("the head was not tracked at the start")
    if "observation.environment_state" in rows:
        values = rows["observation.environment_state"][0].reshape(-1, 7)
    else:  # recorded before object poses were stored: every object began at its usual place
        model = build_model(cfg)
        values = [model.qpos0[model.joint(n).qposadr[0] :][:7] for n in task.objects]
    starts = {n: (v[:3].copy(), v[3:].copy()) for n, v in zip(task.objects, values)}
    s = Source(
        episode,
        {a: target[:, i, :3] for i, a in enumerate(ARMS)}, {a: target[:, i, 3:] for i, a in enumerate(ARMS)},
        {a: grip[:, i].clip(0, 1) for i, a in enumerate(ARMS)},
        {a: rows["engaged"][:, i] > 0.5 for i, a in enumerate(ARMS)},
        {a: vr[:, i + 1] for i, a in enumerate(ARMS)}, vr[:, 0], starts, [],
    )  # fmt: skip
    s.holds = _find_holds(s, {a: opening[:, i] for i, a in enumerate(ARMS)}, cfg, task)
    return s


def _find_holds(s: Source, opening: dict, cfg, task) -> list[Hold]:
    """Every grasp point of the task must be taken exactly once; anything else is ambiguous."""
    points = {}
    for name, g in task.grasps.items():
        p, q = s.starts[g.body]
        points[name] = p + rotate(q, np.array(g.point, float))
    taken: dict[str, tuple] = {}
    need = round(cfg.assist.hold_time_s * cfg.timing.record_hz)
    for arm in ARMS:
        edges = np.diff((s.grip[arm] > 0.5).astype(int), prepend=0, append=0)
        for a, b in zip(np.flatnonzero(edges > 0), np.flatnonzero(edges < 0)):
            blocked = opening[arm][a:b] - 2 * GRIPPER_MAX * (1 - s.grip[arm][a:b]) > cfg.assist.hold_gap
            if blocked[-need:].sum() < need:
                continue  # closed on nothing, or lost it
            gap = {n: np.linalg.norm(p - s.pos[arm][a]) for n, p in points.items()}
            name = min(gap, key=gap.get)
            if gap[name] > cfg.augment.match:
                raise SourceError(f"{arm} arm grasped something {100 * gap[name]:.0f} cm from any known object")
            if name in taken:
                raise SourceError(f"{name} was grasped more than once")
            if b >= len(s.head):
                raise SourceError(f"{name} was never released")
            taken[name] = (arm, int(a), int(b))
    if missing := set(points) - set(taken):
        raise SourceError(f"never held: {', '.join(sorted(missing))}")

    holds = []
    for body in dict.fromkeys(g.body for g in task.grasps.values()):
        mine = [taken[n] for n, g in task.grasps.items() if g.body == body]
        begin, end = max(a for _, a, _ in mine), min(b for *_, b in mine)
        if begin >= end:
            raise SourceError(f"{body} was not held by both hands at once")
        path = np.mean([s.pos[arm][: end + 1] - s.pos[arm][begin] for arm, *_ in mine], axis=0)
        up = np.flatnonzero(path[begin:, 2] > cfg.augment.lifted)
        if not len(up):
            raise SourceError(f"{body} was not lifted")
        lift = begin + int(up[0])
        far = np.flatnonzero(np.linalg.norm(path[lift:, :2] - path[-1, :2], axis=1) > cfg.augment.near_goal)
        place = lift + int(far[-1]) + 1 if len(far) else lift
        holds.append(Hold(body, {a: c for a, c, _ in mine}, {a: o for a, _, o in mine}, lift, place))
    return sorted(holds, key=lambda h: h.lift)


# ---- the new motion ----


def _ramp(points: np.ndarray, first: int, last: int) -> np.ndarray:
    """0 to 1 between two frames, smooth over the distance moved: it waits whenever the arm waits."""
    step = np.linalg.norm(np.diff(points, axis=0, prepend=points[:1]), axis=1)
    step[: first + 1] = step[last + 1 :] = 0
    total = step.sum()
    x = np.cumsum(step) / total if total > 1e-6 else (np.arange(len(points)) >= last).astype(float)
    return x**3 * (10 - 15 * x + 6 * x * x)


def heading(q) -> float:
    x = rotate(np.asarray(q, float), np.array([1.0, 0, 0]))
    return float(np.arctan2(x[1], x[0]))


def warp(s: Source, starts: dict, near_object: float) -> tuple[dict, dict]:
    """Fingertip paths for new object starts. Near an object they move rigidly with it; elsewhere they blend back."""
    pos, quat = {a: p.copy() for a, p in s.pos.items()}, {a: q.copy() for a, q in s.quat.items()}
    free_from = dict.fromkeys(ARMS, 0)
    for h in s.holds:
        old, new = s.starts[h.body], starts[h.body]
        shift = np.asarray(new[0]) - old[0]
        turn = np.angle(np.exp(1j * (heading(new[1]) - heading(old[1]))))
        # one common weight while the object is held, so that two hands keep their distance
        middle = np.mean([s.pos[a] for a in h.close], axis=0)
        carry = 1 - _ramp(middle, h.lift, h.place)
        for arm, close in h.close.items():
            p = s.pos[arm]
            away = np.flatnonzero(np.linalg.norm(p[free_from[arm] : close] - p[close], axis=1) > near_object)
            near = free_from[arm] + int(away[-1]) + 1 if len(away) else free_from[arm]
            # an arm that starts next to its object starts next to it in the new scene too
            reach = _ramp(p, free_from[arm], near) if near else np.ones(len(p))
            w = np.minimum(reach, carry)
            for i in np.flatnonzero(w):
                r = yaw_quat(w[i] * turn)
                pos[arm][i] = old[0] + w[i] * shift + rotate(r, p[i] - old[0])
                quat[arm][i] = quat_mul(r, s.quat[arm][i])
            left = np.flatnonzero(np.linalg.norm(p[h.open[arm] :] - p[h.open[arm]], axis=1) > near_object)
            free_from[arm] = h.open[arm] + int(left[0]) if len(left) else len(p) - 1
    return pos, quat


def _turns(q: np.ndarray) -> np.ndarray:
    return 2 * np.arccos(np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0, 1))


def retime(s: Source, pos: dict, quat: dict, cfg) -> np.ndarray:
    """Time of each source frame in the new episode: longer where the added distance would need too much speed."""
    fps, slow = cfg.timing.record_hz, np.ones(len(s.head) - 1)
    for a in ARMS:
        for new, old, limit in (
            (np.linalg.norm(np.diff(pos[a], axis=0), axis=1), np.linalg.norm(np.diff(s.pos[a], axis=0), axis=1), cfg.augment.speed),
            (_turns(quat[a]), _turns(s.quat[a]), cfg.augment.turn),
        ):
            slow = np.maximum(slow, new / np.maximum(old, limit / fps))
    return np.concatenate([[0], np.cumsum(slow)]) / fps


def _blend(values: np.ndarray, at: np.ndarray) -> np.ndarray:
    i = np.minimum(at.astype(int), len(values) - 2)
    f = (at - i)[:, None]
    return values[i] * (1 - f) + values[i + 1] * f


def _blend_quat(q: np.ndarray, at: np.ndarray) -> np.ndarray:
    flips = np.cumprod(np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1.0, 1.0))
    out = _blend(q * np.concatenate([[1.0], flips])[:, None], at)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


# ---- execution ----


class Pilot:
    """Holds virtual controllers in the poses for which the live mapping gives the wanted fingertip target."""

    def __init__(self, core, head: Pose, hands: dict[str, Pose]):
        self.core, self.head, self.hands = core, head, hands
        self.seq, self.now = 0, 0.0

    def follow(self, side: str, target: Pose) -> None:
        m, sup = self.core.maps[side], self.core.supervisor
        if m.engaged:
            room = yaw_quat(sup.yaw)
            turn = rotate(room, rotvec(quat_mul(target.quat, quat_conj(m.ee0.quat))))
            self.hands[side] = Pose(
                m.hand0.pos + rotate(room, target.pos - m.ee0.pos) / m.scale, quat_mul(from_rotvec(turn), m.hand0.quat)
            )

    def drift(self, side: str, goal: Pose, ticks: int) -> None:
        """Bring a free hand to where the next clutch begins."""
        now = self.hands[side]
        turn = rotvec(quat_mul(goal.quat, quat_conj(now.quat)))
        self.hands[side] = Pose(now.pos + (goal.pos - now.pos) / ticks, quat_mul(from_rotvec(turn / ticks), now.quat))

    def command(self, grip: dict, trigger: dict, buttons=()) -> XRFrame:
        self.seq += 1
        hands = {a: Hand(True, self.hands[a], float(grip[a]), float(trigger[a])) for a in ARMS}
        frame = XRFrame(self.seq, self.now, self.now, hands, self.head, frozenset(buttons))
        self.core.command(frame, self.now)
        self.now += self.core.dt
        return frame


def run_trial(cfg, s: Source, seed: int, attempt: int) -> dict:
    """One new episode. `rows` holds (joint positions, dataset row) per recorded frame, and is empty on failure."""
    core = TeleopCore(cfg)
    core.rng = np.random.default_rng([seed, attempt])
    core.reset_objects()  # draws from the same distribution as live control
    starts = {n: core.object_poses()[n] for n in core.task.objects}
    pos, quat = warp(s, starts, cfg.augment.near_object)
    times = retime(s, pos, quat, cfg)
    at = np.interp(np.arange(int(times[-1] / core.dt) + 1) * core.dt, times, np.arange(len(times)))
    frame_of = np.rint(at).astype(int)
    pos, quat = {a: _blend(pos[a], at) for a in ARMS}, {a: _blend_quat(quat[a], at) for a in ARMS}
    grip = {a: np.interp(at, np.arange(len(times)), s.grip[a]) for a in ARMS}
    engaged = {a: s.engaged[a][frame_of] for a in ARMS}
    head_pos, head_quat = _blend(s.head[:, :3], at), _blend_quat(s.head[:, 3:], at)

    pilot = Pilot(core, Pose(head_pos[0], head_quat[0]), {})
    for i, a in enumerate(ARMS):
        seen = s.hand[a][~np.isnan(s.hand[a]).any(axis=1)]
        beside = s.head[0, :3] + rotate(yaw_quat(head_yaw(pilot.head)), np.array([0.35, 0.2 - 0.4 * i, -0.5]))
        pilot.hands[a] = Pose(seen[0, :3], seen[0, 3:]) if len(seen) else Pose(beside, np.array([1.0, 0, 0, 0]))
    result = {"attempt": attempt, "source_episode": s.episode, "rows": [],
              "objects": {n: [round(float(x), 5) for x in np.concatenate(p)] for n, p in starts.items()}}  # fmt: skip

    _lead_in(core, pilot, {a: Pose(pos[a][0], quat[a][0]) for a in ARMS}, {a: grip[a][0] for a in ARMS})
    core.reset_objects(starts)
    if core.supervisor.state != State.READY:
        return result | {"failure": f"could not reach the first pose: {core.supervisor.reason}"}

    edges = {a: np.flatnonzero(np.diff(engaged[a].astype(int), prepend=0) > 0) for a in ARMS}
    every = cfg.timing.control_hz // cfg.timing.record_hz
    miss, tilt, top, slips, limited, rows = 0.0, 0.0, dict.fromkeys(starts, 0.0), 0, 0, []
    blocked = None
    for k in range(len(at)):
        row = None
        if k % every == 0:
            qpos, row = core.data.qpos.copy(), dataset_row.observe(core)
        pilot.head = Pose(head_pos[k], head_quat[k])
        for a in ARMS:
            if engaged[a][k]:
                pilot.follow(a, Pose(pos[a][k], quat[a][k]))
            elif (following := edges[a][edges[a] > k]).size:
                goal = s.hand[a][frame_of[following[0]]]
                if not np.isnan(goal).any():
                    pilot.drift(a, Pose(goal[:3], goal[3:]), following[0] - k)
        stamp = pilot.now
        frame = pilot.command({a: engaged[a][k] for a in ARMS}, {a: grip[a][k] for a in ARMS})
        if row is not None:
            rows.append((qpos, dataset_row.complete(core, row, frame, stamp)))
        core.simulate()
        if core.supervisor.state != State.READY:
            return result | {"failure": core.supervisor.reason}
        slips += any(core.slip.values())
        for a in ARMS:
            if engaged[a][k]:
                away, angle = pose_error(core.ik.ee(a), Pose(pos[a][k], quat[a][k]))
                miss, tilt = max(miss, away), max(tilt, angle)
                limited += bool(core.ik.at_limit(a, cfg.metrics.limit_eps).any())
                if core.maps[a].contact and not blocked and not core.help.holding[a] and grip[a][k] < 0.5:
                    blocked = a  # an open hand should touch nothing
        for n, (p, _) in core.object_poses().items():
            if n in top:
                top[n] = max(top[n], p[2] - starts[n][0][2])
    result |= {"seconds": round(len(at) * core.dt, 2), "max_miss_mm": round(1e3 * miss, 1),
               "max_turn_miss_deg": round(math.degrees(tilt), 1), "slip_share": round(slips / len(at), 3),
               "limit_s": round(limited * core.dt, 2), "open_hand_blocked": blocked, "failure": None}  # fmt: skip
    if core.success():
        return result | {"rows": rows}
    return result | {"failure": _why(core, starts, top) + (f" ({blocked} open hand hit something)" if blocked else "")}


def _lead_in(core, pilot: Pilot, first: dict, trigger: dict) -> None:
    """Move from home to the first pose, then let go."""
    open_, closed = dict.fromkeys(ARMS, 0), dict.fromkeys(ARMS, 1)
    for buttons in ((), ("arm",), ()):
        pilot.command(open_, trigger, buttons)
        core.simulate()
    home, steps = {a: core.ik.ee(a) for a in ARMS}, round(LEAD_IN_S / core.dt)
    for i in range(round((LEAD_IN_S + 0.3) / core.dt)):
        x = min(i / steps, 1.0)
        x = x**3 * (10 - 15 * x + 6 * x * x)
        for a in ARMS:
            turn = rotvec(quat_mul(first[a].quat, quat_conj(home[a].quat)))
            goal = Pose(home[a].pos + x * (first[a].pos - home[a].pos), quat_mul(from_rotvec(x * turn), home[a].quat))
            pilot.follow(a, goal)
        pilot.command(closed, trigger)
        core.simulate()
    for _ in range(round(0.2 / core.dt)):
        pilot.command(open_, trigger)
        core.simulate()


def _why(core, starts: dict, top: dict) -> str:
    """The first object, in task order, that explains why the task is not complete."""
    poses = core.object_poses()
    goal = poses[core.task.fixed[0]][0]
    for n in starts:
        if top[n] < core.cfg.augment.lifted / 2:
            return f"{n} was not lifted"
    far = max(starts, key=lambda n: np.linalg.norm(poses[n][0][:2] - goal[:2]))
    return f"{far} ended {100 * np.linalg.norm(poses[far][0][:2] - goal[:2]):.0f} cm from the goal"


# ---- many trials, and the dataset ----


def trials(cfg, sources: list[Source], seed: int, jobs: int, limit: int):
    """Yields results in attempt order, so the outcome does not depend on the number of processes."""
    threads = child_env(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with threads, ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        waiting, following = [], iter(range(limit))
        try:
            while True:
                while len(waiting) < 2 * jobs and (i := next(following, None)) is not None:
                    waiting.append(pool.submit(run_trial, cfg, sources[i % len(sources)], seed, i))
                if not waiting:
                    return
                yield waiting.pop(0).result()
        finally:
            pool.shutdown(cancel_futures=True)


class Writers:
    """Several camera processes, each with its own part of the dataset. The parts are joined at the end."""

    def __init__(self, cfg, root: Path, count: int):
        self.root, self.parts = root, root.parent / f".{root.name}_parts"
        self.roots = [root] if count == 1 else [self.parts / f"{i}" for i in range(count)]
        self.cams = [CameraProcess(cfg, r, preview=False) for r in self.roots]
        self.saved: list[list[int]] = [[] for _ in self.cams]  # trial numbers, in the order of their episodes
        self.sent = [[] for _ in self.cams]
        for r, cam in zip(self.roots, self.cams):
            r.parent.mkdir(parents=True, exist_ok=True)
            cam.start()

    def add(self, n: int, rows: list, text: str) -> None:
        i = n % len(self.cams)
        cam = self.cams[i]
        while cam.pending > len(rows):  # at most about two episodes in memory per writer
            self._poll()
            time.sleep(0.02)
        cam.begin(text)
        for qpos, row in rows:
            cam.snapshot(qpos, row, 0.0)
        cam.save()
        self.sent[i].append(n)
        self._poll()

    def _poll(self) -> None:
        for i, cam in enumerate(self.cams):
            for kind, *args in cam.poll():
                if kind == "error":
                    raise RuntimeError(args[0])
                if kind == "saved":
                    self.saved[i].append(self.sent[i][len(self.saved[i])])

    def free_gb(self) -> float:
        """Disk space left once the parts have been joined, which needs a second copy of them."""
        copy = sum(f.stat().st_size for f in self.parts.rglob("*") if f.is_file()) if self.parts.exists() else 0
        return (shutil.disk_usage(self.root.parent).free - copy) / 1e9

    def close(self) -> list[int]:
        """Finish and join. Returns the trial number of each episode."""
        while any(cam.pending for cam in self.cams):
            self._poll()
            time.sleep(0.02)
        self.stop()
        self._poll()
        if self.saved != self.sent:
            raise RuntimeError("some episodes were not saved")
        used = [r for r, saved in zip(self.roots, self.saved) if saved]
        if used and self.roots != [self.root]:
            with child_env(HF_HUB_OFFLINE="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1"):
                import av
                from lerobot.datasets.aggregate import aggregate_datasets

                av.logging.set_libav_level(av.logging.ERROR)
                warnings.filterwarnings("ignore", message="Cannot enable progress bars")
                aggregate_datasets([REPO_ID] * len(used), REPO_ID, roots=used, aggr_root=self.root)
            shutil.copy(used[0] / "meta" / CONFIG_FILE, self.root / "meta" / CONFIG_FILE)
        return [n for part in self.saved for n in part]

    def stop(self) -> None:
        for cam in self.cams:
            cam.stop()

    def clean(self) -> None:
        shutil.rmtree(self.parts, ignore_errors=True)


def affordable(jobs: int, writers: int) -> tuple[int, int]:
    """Process counts that fit in the free memory and the processor."""
    memory = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    room = int(memory["MemAvailable"].split()[0]) / 1e6 - SPARE_GB
    writers = max(1, min(writers, int((room - SIM_GB) / WRITER_GB))) if writers else 0
    return max(1, min(jobs, (os.cpu_count() or 2) - 2, int((room - writers * WRITER_GB) / SIM_GB))), writers


def augment(src: Path, out: Path | None, count: int, spread: float, yaw: float, jobs: int, writers: int, seed: int,
            episodes=None, skip_warned: bool = False, settings=()) -> dict:  # fmt: skip
    """Make `count` successful episodes. Without `out` nothing is rendered or saved; only the result is returned."""
    from .tasks import TASKS

    saved = src / "meta" / CONFIG_FILE
    options = [f"scene.randomize={spread}", f"scene.randomize_yaw={yaw}", "assist.mode=cue"]  # no second pull
    cfg = load_config(str(saved) if saved.exists() else None, [*settings, *options], strict=False)
    now = load_config(overrides=settings)
    cfg.augment, cfg.raw["augment"] = now.augment, now.raw["augment"]  # not those stored with the source
    task = TASKS[cfg.scene.task]
    sources, skipped = read_sources(src, cfg, task, episodes, warned_episodes(src) if skip_warned else None)
    for e, why in skipped.items():
        print(f"source episode {e} skipped: {why}", flush=True)
    if not sources:
        raise SourceError("no usable source episode")
    wanted, (jobs, writers) = (jobs, min(writers, count) if out else 0), affordable(jobs, min(writers, count) if out else 0)
    if (jobs, writers) != wanted:
        print(f"using {jobs} simulation and {writers} writer processes, to fit in memory", flush=True)
    log, done, stopped, begin = [], 0, None, time.perf_counter()
    writer = Writers(cfg, out, writers) if out else None
    try:
        for r in trials(cfg, sources, seed, jobs, cfg.augment.tries * count):
            rows = r.pop("rows")
            log.append(r)
            if r["failure"]:
                print(f"attempt {r['attempt']} (source {r['source_episode']}) failed: {r['failure']}", flush=True)
                continue
            if writer:
                if writer.free_gb() < cfg.augment.min_free_gb:
                    log.pop()
                    stopped = f"less than {cfg.augment.min_free_gb:g} GB of disk would be left"
                    break
                writer.add(done, rows, task.text)
            done += 1
            if done == count:
                break
        order = writer.close() if writer else list(range(done))
    finally:
        if writer:
            writer.stop()
            writer.clean()
    if done < count and not stopped:
        stopped = f"{len(log)} attempts were not enough"
    good = [r for r in log if not r["failure"]]
    info = {
        "source": str(src), "note": NOTE, "clock": "simulated", "seed": seed, "spread_m": spread, "yaw_rad": yaw,
        "attempts": len(log), "saved": done, "success_rate": round(done / max(len(log), 1), 3), "stopped": stopped,
        "failures": dict(Counter(r["failure"] for r in log if r["failure"])), "skipped_sources": skipped,
        "episodes": [{"episode": i, **{k: v for k, v in good[n].items() if k != "failure"}} for i, n in enumerate(order)],
        "failed": [r for r in log if r["failure"]],
    }  # fmt: skip
    if out and done:
        (out / "meta" / ORIGIN_FILE).write_text(json.dumps(info, indent=1))
    return info | {"wall_s": time.perf_counter() - begin}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="piper-teleop augment", description=__doc__)
    p.add_argument("source", help="dataset with recorded episodes")
    p.add_argument("--out", metavar="DIR", help="new dataset; without it only the success rate is measured")
    p.add_argument("--count", type=int, default=16, help="successful episodes wanted")
    p.add_argument("--spread", type=float, default=0.04, help="objects start up to this far from their usual place [m]")
    p.add_argument("--yaw", type=float, default=0.0, help="and turned by up to this angle [rad]")
    p.add_argument("--jobs", type=int, default=8, help="simulation processes; fewer if memory is short")
    p.add_argument("--writers", type=int, default=2, help="processes that render and encode, fewer if memory is short")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, nargs="+", metavar="N", help="source episodes to use; default all")
    p.add_argument("--skip-warned", action="store_true", help="leave out source episodes that `quality` flags or rejects")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one config value, such as augment.speed=0.2")
    a = p.parse_args(argv)
    src, out = Path(a.source), Path(a.out) if a.out else None
    if not (src / "meta" / "info.json").exists():
        p.error(f"{src} is not a dataset (no meta/info.json)")
    if out and out.exists():
        p.error(f"{out} exists already; choose a new folder")
    if min(a.count, a.jobs, a.writers) < 1 or min(a.spread, a.yaw) < 0:
        p.error("--count, --jobs and --writers must be at least 1, --spread and --yaw not negative")
    try:
        r = augment(src, out, a.count, a.spread, a.yaw, a.jobs, a.writers, a.seed, a.episodes, a.skip_warned, a.set)
    except (SourceError, ConfigError) as e:
        p.error(str(e))
    print(f"{r['saved']} of {r['attempts']} attempts completed the task ({100 * r['success_rate']:.0f} %)")
    for why, n in r["failures"].items():
        print(f"  {n} x {why}")
    print(f"{r['wall_s']:.0f} s, {60 * r['saved'] / r['wall_s']:.1f} episodes per minute")
    if out and r["saved"]:
        size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
        print(f"saved to {out}: {size / r['saved']:.1f} MB per episode")
    if r["stopped"]:
        print(f"PROBLEM: stopped early, {r['stopped']}")
    return int(bool(r["stopped"]))


if __name__ == "__main__":
    raise SystemExit(main())
