"""Scores every episode of a recorded dataset: is it worth keeping, and how efficiently was it collected?

Only the table is read, never the video. Hard rejects and soft warnings are kept apart, and every one names the
measurement behind it. There is no combined score.
"""

import argparse
import json
import multiprocessing as mp
import shutil
from pathlib import Path

import mujoco
import numpy as np

from .camera import CONFIG_FILE, REPO_ID, child_env
from .config import load_config
from .dataset_check import ORIGIN_FILE, simulated_origin
from .scene import ARMS, ArmIndex, build_model, touch_groups

# An episode is rejected when one of these fails.
REJECT = {
    "min_duration_s": 2.0,
    "min_travel_m": 0.05,  # fingertip path under operator control, best arm
    "max_wall_gap_s": 0.5,  # longest pause between two recorded frames
    "max_rate_error": 0.05,  # wall-clock frame rate against the dataset fps
}
# Rule sets to choose from. `strict` is for data that is handed over; the operator hears about it after each take.
RULES = {
    "basic": REJECT,
    "strict": REJECT | {
        "max_limit_engaged_share": 0.05,  # of the engaged time of each arm, with a joint at its limit
        "max_tracking_drops": 0,
        "max_late_frames": 0,
        "max_idle_share": 0.25,
        "max_lead_idle_s": 2.0,
        "max_trail_idle_s": 2.0,
        "max_arm_contact_frames": 0,
        "max_table_contact_frames": 0,
    },
}  # fmt: skip
# An episode is only flagged when one of these fails.
WARN = {
    "max_idle_share": 0.30,
    "max_lead_idle_s": 2.0,
    "max_trail_idle_s": 2.0,
    "max_clutches": 4,  # per arm
    "min_sparc": -3.0,  # median over the movements; good demos score about -2, with a 1 mm tremor -3.5 or less
    "min_ldlj": -16.0,  # the same: about -13.5, with tremor -17 or less
    "max_tracking_drops": 0,  # tracking lost while that arm was engaged
    "max_limit_share": 0.05,
    "max_joint_error_rad": 0.05,
    "max_late_share": 0.01,
    "max_help_share": 0.30,
}
# How the measurements are made.
MEASURE = {
    "joint_moving_rad_s": 0.05,  # an arm moves when one joint is faster than this ...
    "gripper_moving_m_s": 0.01,  # ... or its gripper is
    "segment_speed_m_s": 0.02,  # a movement is an engaged stretch with the fingertip above this speed
    "segment_dip_s": 0.15,  # shorter dips below it stay inside the movement, so hesitation lowers its score
    "segment_min_s": 0.5,
    "segment_min_peak_m_s": 0.05,
    "late_frame": 1.5,  # frame periods after which a frame counts as late
    "success_frames": 5,  # the task must be complete in all of the last frames
    "help_m": 0.001,  # smallest grasp correction that counts as pulling
    "same_start_m": 0.005,  # two starts are the same when every object is this close ...
    "same_start_rad": 0.05,  # ... and turned by less than this
    "session_gap_s": 300.0,  # a longer pause starts a new session
}
GAPS = ("arm_gap_min_m", "table_gap_min_m", "arm_contact_frames", "table_contact_frames")
SPARC_MAX_HZ, SPARC_MIN_AMPLITUDE, SPARC_PAD = 10.0, 0.05, 4  # values from the paper

COLUMNS = (
    "episode_index", "frame_index", "timestamp", "observation.state", "action", "observation.velocity",
    "observation.ee_pose", "observation.vr_tracked", "engaged", "wall_time",
    "observation.environment_state", "assist", "holding", "blocked",
)  # fmt: skip
OPTIONAL = ("observation.environment_state", "assist", "holding", "blocked")  # absent from older datasets


# ---- smoothness: Balasubramanian et al. 2015, J NeuroEng Rehabil 12:112. Both are negative; nearer 0 is smoother ----


def sparc(speed: np.ndarray, fs: float) -> float:
    """Spectral arc length of a speed profile, up to the last frequency above the amplitude threshold."""
    n = 2 ** (int(np.ceil(np.log2(len(speed)))) + SPARC_PAD)
    f, mag = np.fft.rfftfreq(n, 1 / fs), np.abs(np.fft.rfft(speed, n))
    if not mag[0] > 0:
        return float("nan")
    mag, f = mag[f <= SPARC_MAX_HZ] / mag[0], f[f <= SPARC_MAX_HZ]
    end = np.flatnonzero(mag >= SPARC_MIN_AMPLITUDE)[-1] + 1
    if end < 2:
        return float("nan")
    return float(-np.hypot(np.diff(f[:end]) / f[end - 1], np.diff(mag[:end])).sum())


def ldlj(velocity: np.ndarray, fs: float) -> float:
    """Log dimensionless jerk of a velocity (n, axes): -ln(T^3 / v_peak^2 * integral |jerk|^2 dt).

    The article prints T^5, which has a unit left over; T^3 is dimensionless and is what the authors' code uses.
    """
    jerk = np.diff(velocity, 2, axis=0) * fs**2
    peak, area = np.linalg.norm(velocity, axis=1).max(), (jerk**2).sum() / fs
    if peak == 0 or area == 0:
        return float("nan")
    return float(-np.log((len(velocity) / fs) ** 3 / peak**2 * area))


def segments(speed: np.ndarray, engaged: np.ndarray, fs: float) -> list[tuple[int, int]]:
    """Movements as (start, end) frames; see MEASURE for the rules."""
    m, found = MEASURE, []
    for start, end in _runs(engaged & (speed > m["segment_speed_m_s"])):
        if found and start - found[-1][1] <= m["segment_dip_s"] * fs and engaged[found[-1][1] : start].all():
            found[-1] = (found[-1][0], end)
        else:
            found.append((start, end))
    return [
        (a, b)
        for a, b in found
        if b - a >= m["segment_min_s"] * fs and speed[a:b].max() >= m["segment_min_peak_m_s"]
    ]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges > 0).tolist(), np.flatnonzero(edges < 0).tolist()))


# ---- reading ----


def _read(root: Path) -> dict[str, np.ndarray]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = sorted((root / "data").glob("*/*.parquet"))
    if not files:
        raise ValueError(f"{root} has no data files")
    have = set(pq.read_schema(files[0]).names)
    if missing := [c for c in COLUMNS if c not in have and c not in OPTIONAL]:
        raise ValueError(f"{root} was not recorded by this pipeline; missing {', '.join(missing)}")
    names = [c for c in COLUMNS if c in have]
    table = pa.concat_tables([pq.read_table(f, columns=names).replace_schema_metadata(None) for f in files])
    out = {}
    for name in names:
        column = table[name].combine_chunks()
        while pa.types.is_list(column.type) or pa.types.is_fixed_size_list(column.type):
            column = column.flatten()
        out[name] = column.to_numpy(zero_copy_only=False).astype(float).reshape(len(table), -1)
    return out


class _Scene:
    """What the model knows and the table does not: joint limits and the places of fixed bodies."""

    def __init__(self, root: Path, info: dict):
        from .tasks import TASKS

        saved = root / "meta" / CONFIG_FILE
        cfg = load_config(str(saved) if saved.exists() else None, strict=False)
        names = info["features"].get("observation.environment_state", {}).get("names") or []
        self.objects = tuple(dict.fromkeys(n[: max(n.rfind("_"), n.rfind("."))] for n in names))
        self.task = next((k for k, t in TASKS.items() if set(t.objects) == set(self.objects)), None)
        if self.task:
            cfg.scene.task, self.success = self.task, TASKS[self.task].success
        model = self.model = build_model(cfg)
        self._prepare_gaps(model)
        self.fixed = (
            {n: (model.body(n).pos, model.body(n).quat) for n in TASKS[self.task].fixed} if self.task else {}
        )
        margin = (
            cfg.ik.limit_margin + cfg.metrics.limit_eps
        )  # the IK stops limit_margin before the real limit
        self.low, self.high = np.array([ArmIndex(model, a).range for a in ARMS]).transpose(2, 0, 1)
        self.low, self.high = self.low + margin, self.high - margin

    def done(self, row: np.ndarray) -> bool:
        poses = {n: (p[:3], p[3:]) for n, p in zip(self.objects, row.reshape(-1, 7))}
        return bool(self.success(poses | self.fixed))

    def _prepare_gaps(self, model) -> None:
        self.data, self.arms = mujoco.MjData(model), [ArmIndex(model, a) for a in ARMS]
        groups = np.where(model.geom_contype > 0, touch_groups(model), 0)
        left, right, self.table = np.flatnonzero(groups == 1), np.flatnonzero(groups == 2), model.geom("table").id
        self.arm_pairs = np.array([(a, b) for a in left for b in right])
        self.table_pairs = np.array([(a, self.table) for a in (*left, *right)])

    def gaps(self, state: np.ndarray) -> dict:
        """Smallest gaps of an episode, below 0 when shapes overlap, and the frames with contact.

        Only the opening of a gripper is recorded; both fingers move equally far.
        """
        m, d, best = self.model, self.data, [1.0, 1.0]
        touched = np.zeros(2, int)
        for row in state.reshape(-1, 2, 7):
            for arm, values in zip(self.arms, row):
                d.qpos[arm.q], d.qpos[arm.finger_q] = values[:6], [values[6] / 2, -values[6] / 2]
            mujoco.mj_kinematics(m, d)
            a, b = self.arm_pairs.T
            apart = np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b], axis=1) - m.geom_rbound[a] - m.geom_rbound[b]
            top, part = d.geom_xpos[self.table][2] + m.geom_size[self.table][2], self.table_pairs[:, 0]
            above = d.geom_xpos[part][:, 2] - m.geom_rbound[part] - top
            for i, (pairs, least) in enumerate(((self.arm_pairs, apart), (self.table_pairs, above))):
                nearest = np.inf
                for k in np.argsort(least):  # a bounding sphere further away than the closest pair cannot matter
                    if least[k] > max(min(best[i], nearest), 0):
                        break
                    nearest = min(nearest, mujoco.mj_geomDistance(m, d, *pairs[k], 1.0, None))
                best[i] = min(best[i], nearest)
                touched[i] += nearest <= 0
        return {"arm_gap_min_m": float(best[0]), "table_gap_min_m": float(best[1]),
                "arm_contact_frames": int(touched[0]), "table_contact_frames": int(touched[1])}  # fmt: skip


# ---- one episode ----


def _moving(velocity: np.ndarray) -> np.ndarray:
    """Per frame: a joint or a gripper of either arm moves. `velocity` is (..., 14)."""
    speed = np.abs(velocity.reshape(*velocity.shape[:-1], 2, 7))
    moving = speed[..., :6].max(-1) > MEASURE["joint_moving_rad_s"]
    return (moving | (speed[..., 6] > MEASURE["gripper_moving_m_s"])).any(-1)


def _share(part: np.ndarray, whole: np.ndarray) -> list:
    """Per arm: how much of `whole` is also `part`; 0 when there is nothing."""
    return ((part & whole).sum(0) / np.maximum(whole.sum(0), 1)).tolist()


def _episode(d: dict, scene: _Scene, fps: float) -> dict:
    n, m = len(d["wall_time"]), MEASURE
    wall, frame, engaged = d["wall_time"][:, 0], d["frame_index"][:, 0], d["engaged"] > 0.5
    active = np.flatnonzero(_moving(d["observation.velocity"]))
    gaps = np.diff(wall)

    tip = d["observation.ee_pose"].reshape(n, 2, 7)[..., :3]
    step = np.diff(tip, axis=0)
    driven = engaged[1:] & engaged[:-1]
    scores = []
    for i in range(2):
        v = step[:, i] * fps
        scores += [(sparc(np.linalg.norm(v[a:b], axis=1), fps), ldlj(v[a:b], fps), b - a)
                   for a, b in segments(np.linalg.norm(v, axis=1), driven[:, i], fps)]  # fmt: skip

    joints = np.arange(14).reshape(2, 7)[:, :6]
    command = d["action"][:, joints]
    error = np.abs(command - d["observation.state"][:, joints]).max(-1)[engaged]
    limited = ((command < scene.low) | (command > scene.high)).any(-1)
    lost = d["observation.vr_tracked"] < 0.5
    assist, holding, blocked, env = (d.get(k) for k in ("assist", "holding", "blocked", "observation.environment_state"))
    success = early = None
    if scene.task and env is not None:
        success, early = all(map(scene.done, env[-m["success_frames"] :])), scene.done(env[0])
    finite = all(np.isfinite(v).all() for v in d.values())
    even = (frame == np.arange(n)).all() and np.abs(d["timestamp"][:, 0] - np.arange(n) / fps).max() < 1e-3
    return {
        "success": success, "done_at_start": early, "frames": n, "duration_s": n / fps,
        "idle_share": 1 - len(active) / n,
        "lead_idle_s": (active[0] if len(active) else n) / fps,
        "trail_idle_s": (n - 1 - active[-1] if len(active) else n) / fps,
        "engaged_share": engaged.mean(0).tolist(),
        "clutches": (np.diff(engaged.astype(int), axis=0, prepend=0) > 0).sum(0).tolist(),
        "travel_m": (np.linalg.norm(step, axis=2) * driven).sum(0).tolist(),
        "movements": len(scores),
        "sparc": float(np.median([s[0] for s in scores])) if scores else None,
        "ldlj": float(np.median([s[1] for s in scores])) if scores else None,
        "movement_s": float(np.median([s[2] for s in scores]) / fps) if scores else None,
        "tracking_lost_share": lost.mean(0).tolist(),  # head, left, right
        "tracking_drops": int((lost[1:, 1:] & ~lost[:-1, 1:] & engaged[:-1]).sum()),
        "limit_share": float(limited.any(1).mean()),
        "limit_engaged_share": _share(limited, engaged), "limit_parked_share": _share(limited, ~engaged),
        "blocked_share": None if blocked is None else _share(blocked > 0.5, engaged),
        "blocked_other_arm_share": None if blocked is None else _share(np.abs(blocked - 1) < 0.5, engaged),
        "joint_error_p95_rad": float(np.percentile(error, 95)) if len(error) else None,
        "wall_gap_max_s": float(gaps.max()) if n > 1 else None,
        "wall_gap_min_s": float(gaps.min()) if n > 1 else None,
        "rate_hz": float((n - 1) / (wall[-1] - wall[0])) if n > 1 and wall[-1] > wall[0] else None,
        "late_share": float((gaps > m["late_frame"] / fps).mean()) if n > 1 else 0.0,
        "late_frames": int((gaps > m["late_frame"] / fps).sum()),
        "help_share": None if assist is None else float(((assist[:, :1] > 1.5) & (assist[:, 1:] > m["help_m"])).any(1).mean()),
        "holding_s": None if holding is None else ((holding > 0.5).sum(0) / fps).tolist(),
        **(scene.gaps(d["observation.state"]) if finite else dict.fromkeys(GAPS)),
        "finite": finite, "evenly_spaced": bool(even),
        "wall_start": float(wall[0]), "wall_end": float(wall[-1]),
    }  # fmt: skip


def faults(e: dict, rules: dict) -> list[str]:
    """What breaks the extra limits of the strict rules, in words short enough for the headset."""
    over = lambda key: e[key] is not None and e[key] > rules.get(f"max_{key}", np.inf)
    limit = rules.get("max_limit_engaged_share", np.inf)
    limited = [f"{a} {x:.0%}" for a, x in zip(ARMS, e["limit_engaged_share"]) if x > limit]
    found = [
        (over("arm_contact_frames"), "arms touched"),
        (over("table_contact_frames"), "table touched"),
        (limited, f"joint limit {', '.join(limited)}"),
        (over("tracking_drops"), f"tracking lost {e['tracking_drops']}x"),
        (over("late_frames"), f"late frames: {e['late_frames']}"),
        (over("idle_share"), f"idle {e['idle_share']:.0%}"),
        (over("lead_idle_s"), f"idle {e['lead_idle_s']:.1f} s at start"),
        (over("trail_idle_s"), f"idle {e['trail_idle_s']:.1f} s at end"),
    ]
    return [text for bad, text in found if bad]


class LiveCheck:
    """The strict limits, counted frame by frame while an episode is recorded."""

    def __init__(self, fps: float):
        self.fps, self.frames, self.active, self.first, self.last = fps, 0, 0, None, -1
        self.engaged, self.limited, self.touched = np.zeros(2), np.zeros(2), np.zeros(2, int)
        self.drops = self.late = 0
        self.begin = self.wall = self.before = None

    def add(self, row: dict, limited, touching) -> None:
        """One recorded row, whether each arm is at a joint limit, and whether the arms or the table are touched."""
        engaged, lost, wall = row["engaged"] > 0.5, row["observation.vr_tracked"][1:] < 0.5, float(row["wall_time"][0])
        self.engaged += engaged
        self.limited += engaged & np.asarray(limited)
        self.touched += touching
        if _moving(row["observation.velocity"]):
            self.first, self.last, self.active = self.frames if self.first is None else self.first, self.frames, self.active + 1
        if self.before is None:
            self.begin = wall
        else:
            was_engaged, was_lost = self.before
            self.drops += int((lost & ~was_lost & was_engaged).sum())
            self.late += wall - self.wall > MEASURE["late_frame"] / self.fps
        self.before, self.wall, self.frames = (engaged, lost), wall, self.frames + 1

    def measure(self) -> dict:
        """The same measurements, under the same names, as for a stored episode."""
        n, idle = self.frames, self.first is None
        return {
            "limit_engaged_share": (self.limited / np.maximum(self.engaged, 1)).tolist(), "tracking_drops": self.drops,
            "late_frames": int(self.late), "idle_share": 1 - self.active / n,
            "lead_idle_s": (n if idle else self.first) / self.fps, "trail_idle_s": (n if idle else n - 1 - self.last) / self.fps,
            "rate_hz": (n - 1) / (self.wall - self.begin) if n > 1 else None,
            "arm_contact_frames": int(self.touched[0]), "table_contact_frames": int(self.touched[1]),
        }  # fmt: skip

    def faults(self) -> list[str]:
        e, rules = self.measure(), RULES["strict"]
        off = e["rate_hz"] and abs(e["rate_hz"] / self.fps - 1) > rules["max_rate_error"]
        return ([f"recorded at {e['rate_hz']:.1f} Hz"] if off else []) + faults(e, rules)


def verdict(e: dict, fps: float, rules: dict = REJECT) -> tuple[list[str], list[str]]:
    """Reasons to reject and reasons to look twice. An unknown success is never a reason to reject."""
    r, w, reject, warn = rules, WARN, [], []
    if not e["finite"]:
        reject.append("NaN or infinite values")
    if e["duration_s"] < r["min_duration_s"]:
        reject.append(f"too short ({e['duration_s']:.1f} s)")
    if max(e["travel_m"]) < r["min_travel_m"]:
        reject.append(f"arms never move under operator control ({100 * max(e['travel_m']):.1f} cm)")
    if e["success"] is False:
        reject.append("task not complete at the end")
    if not e["evenly_spaced"]:
        reject.append("broken timing: frame numbers or timestamps are not even")
    if e["wall_gap_max_s"] is not None:
        if e["wall_gap_min_s"] <= 0:
            reject.append("broken timing: the clock runs backwards")
        elif e["wall_gap_max_s"] > r["max_wall_gap_s"]:
            reject.append(f"broken timing: {e['wall_gap_max_s']:.2f} s without a frame")
        elif e["rate_hz"] and abs(e["rate_hz"] / fps - 1) > r["max_rate_error"]:
            reject.append(f"broken timing: recorded at {e['rate_hz']:.1f} Hz, not {fps:g}")

    reject += faults(e, r)

    def over(key, limit, text):
        if e[key] is not None and e[key] > w[limit]:
            warn.append(text)

    if e["done_at_start"]:
        warn.append("task already complete in the first frame")
    over("idle_share", "max_idle_share", f"idle {e['idle_share']:.0%} of the time")
    over("lead_idle_s", "max_lead_idle_s", f"{e['lead_idle_s']:.1f} s idle at the start")
    over("trail_idle_s", "max_trail_idle_s", f"{e['trail_idle_s']:.1f} s idle at the end")
    if max(e["clutches"]) > w["max_clutches"]:
        warn.append(f"clutched {max(e['clutches'])} times with one arm")
    for key in ("sparc", "ldlj"):
        if e[key] is not None and e[key] < w[f"min_{key}"]:
            warn.append(f"jerky motion ({key.upper()} {e[key]:.1f})")
    over("tracking_drops", "max_tracking_drops", f"tracking lost {e['tracking_drops']}x while engaged")
    over("limit_share", "max_limit_share", f"at a joint limit {e['limit_share']:.0%} of the time")
    over(
        "joint_error_p95_rad",
        "max_joint_error_rad",
        f"arm lags its command by {e['joint_error_p95_rad'] or 0:.3f} rad",
    )
    over("late_share", "max_late_share", f"{e['late_share'] or 0:.1%} of the frames came late")
    over("help_share", "max_help_share", f"grasp help pulled {e['help_share'] or 0:.0%} of the time")
    return reject, warn


# ---- the whole dataset ----


def _starts(rows: np.ndarray, objects: tuple) -> dict:
    """Spread of the object start poses (episodes, objects, 7) and how many repeat an earlier one."""
    different = []
    for row in rows:
        for other in different:
            moved = np.linalg.norm(row[:, :3] - other[:, :3], axis=1).max()
            turned = 2 * np.arccos(np.clip(np.abs((row[:, 3:] * other[:, 3:]).sum(1)), 0, 1)).max()
            if moved < MEASURE["same_start_m"] and turned < MEASURE["same_start_rad"]:
                break
        else:
            different.append(row)
    return {
        "episodes": len(rows), "different": len(different),
        "std_m": {n: rows[:, i, :2].std(0).tolist() for i, n in enumerate(objects)},
        "range_m": {n: np.ptp(rows[:, i, :2], axis=0).tolist() for i, n in enumerate(objects)},
    }  # fmt: skip


def _sessions(episodes: list[dict]) -> list[dict]:
    """A session runs from its first to its last recorded frame. A long pause or a clock that restarted ends it."""
    out = []
    for e in episodes:
        if not out or not 0 <= e["wall_start"] - out[-1]["end"] <= MEASURE["session_gap_s"]:
            out.append(
                {"start": e["wall_start"], "end": e["wall_end"], "episodes": 0, "kept": 0, "kept_s": 0.0}
            )
        s = out[-1]
        s["end"], s["episodes"] = e["wall_end"], s["episodes"] + 1
        if not e["reject"]:
            s["kept"], s["kept_s"] = s["kept"] + 1, s["kept_s"] + e["wall_end"] - e["wall_start"]
    return out


def assess(root, rules: str = "basic") -> dict:
    """Measurements and verdict of every episode, and the dataset summary. `rules` names one of RULES."""
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    fps, data, scene = info["fps"], _read(root), _Scene(root, info)
    origin = simulated_origin(root)
    index, episodes, first = data["episode_index"][:, 0], [], {}
    for i in np.unique(index).astype(int).tolist():
        rows = {k: v[index == i] for k, v in data.items()}
        with np.errstate(invalid="ignore"):
            e = {"episode": i} | _episode(rows, scene, fps)
        if origin:
            e["late_share"] = e["late_frames"] = None  # a simulated clock is never late
        e["reject"], e["warn"] = verdict(e, fps, RULES[rules])
        episodes.append(e)
        if not e["reject"] and scene.objects and "observation.environment_state" in rows:
            first[i] = rows["observation.environment_state"][0].reshape(-1, 7)

    kept = [e for e in episodes if not e["reject"]]
    starts = _starts(np.array(list(first.values())), scene.objects) if first else None
    timed = [] if origin else [e for e in episodes if np.isfinite([e["wall_start"], e["wall_end"]]).all()]
    sessions = _sessions(timed)
    hours = sum(s["end"] - s["start"] for s in sessions) / 3600
    notes, sources = [], None
    if origin:
        ids = {e["episode"] for e in kept}
        sources = len({e["source_episode"] for e in origin["episodes"] if e["episode"] in ids})
        notes.append(
            f"SIMULATED: the {len(kept)} kept episodes were made from {sources} source episode(s); "
            "release place, timing and operator style are not new"
        )
    if unknown := sum(e["success"] is None for e in episodes):
        notes.append(
            f"success is unknown for {unknown} episodes (no object poses of a known task); check them by eye"
        )
    if starts is None:
        notes.append("variety of the object starts is unknown")
    elif starts["different"] < starts["episodes"]:
        notes.append(
            f"IDENTICAL STARTS: only {starts['different']} different object layouts in {starts['episodes']} kept episodes"
        )
    return {
        "dataset": str(root), "fps": fps, "task": scene.task,
        "rules": rules, "thresholds": {"reject": RULES[rules], "warn": WARN, "measure": MEASURE},
        "summary": {
            "episodes": len(episodes), "kept": len(kept), "rejected": [e["episode"] for e in episodes if e["reject"]],
            "kept_with_warnings": sum(bool(e["warn"]) for e in kept),
            "usable_min": sum(e["duration_s"] for e in kept) / 60,
            "source_episodes": sources, "starts": starts, "sessions": sessions, "session_min": 60 * hours if hours else None,
            "usable_per_hour": len(kept) / hours if hours else None,
            "usable_time_share": sum(s["kept_s"] for s in sessions) / 3600 / hours if hours else None,
            "notes": notes,
        },
        "episodes": episodes,
    }  # fmt: skip


def clean(root: Path, out: Path, rejected: list[int]) -> None:
    """Copy the dataset without the rejected episodes. The source is only read."""
    with child_env(HF_HUB_OFFLINE="1", TQDM_DISABLE="1"), mp.get_context("spawn").Pool(1) as pool:
        pool.apply(_clean, (Path(root), Path(out), rejected))
        pool.close()  # a clean exit; leaving the block would kill the worker
        pool.join()


def _clean(root: Path, out: Path, rejected: list[int]) -> None:
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if out.exists():
        raise ValueError(f"{out} already exists")
    try:
        delete_episodes(LeRobotDataset(REPO_ID, root=root), rejected, output_dir=out, repo_id=REPO_ID)
        if (root / "meta" / CONFIG_FILE).exists():
            shutil.copy(root / "meta" / CONFIG_FILE, out / "meta" / CONFIG_FILE)
        if origin := simulated_origin(root):
            left = [e for e in origin["episodes"] if e["episode"] not in rejected]
            origin["episodes"] = [e | {"episode": i} for i, e in enumerate(left)]
            (out / "meta" / ORIGIN_FILE).write_text(json.dumps(origin, indent=1))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)  # half a dataset looks like a whole one
        raise


# ---- output ----


def _plain(x):
    """JSON has no NaN."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def _num(x, spec=".1f", factor=1) -> str:
    return "n/a" if x is None else format(factor * x, spec)


def table(r: dict) -> str:
    head = ("ep", "verdict", "done", "sec", "idle%", "lead/trail s", "engaged% L/R", "clutch", "moves", "SPARC", "LDLJ",
            "lost%", "limit%", "engaged L/R", "parked L/R", "arm gap mm", "table mm", "err mrad", "late%", "help%", "block% L/R",
            "hold s")  # fmt: skip
    pair = lambda x: "n/a" if x is None else "/".join(_num(v, ".0f", 100) for v in x)
    rows = [head]
    for e in r["episodes"]:
        rows.append((
            str(e["episode"]), "REJECT" if e["reject"] else "warn" if e["warn"] else "keep",
            {None: "?", True: "yes", False: "no"}[e["success"]], _num(e["duration_s"]), _num(e["idle_share"], ".0f", 100),
            f"{e['lead_idle_s']:.1f}/{e['trail_idle_s']:.1f}", pair(e["engaged_share"]),
            "/".join(map(str, e["clutches"])), str(e["movements"]), _num(e["sparc"], ".2f"), _num(e["ldlj"], ".2f"),
            _num(max(e["tracking_lost_share"]), ".0f", 100), _num(e["limit_share"], ".0f", 100),
            pair(e["limit_engaged_share"]), pair(e["limit_parked_share"]),
            _num(e["arm_gap_min_m"], ".1f", 1000), _num(e["table_gap_min_m"], ".1f", 1000),
            _num(e["joint_error_p95_rad"], ".0f", 1000), _num(e["late_share"], ".0f", 100), _num(e["help_share"], ".0f", 100),
            pair(e["blocked_share"]), "n/a" if e["holding_s"] is None else "/".join(f"{x:.1f}" for x in e["holding_s"]),
        ))  # fmt: skip
    widths = [max(map(len, column)) for column in zip(*rows)]
    lines = ["  ".join(c.rjust(w) for c, w in zip(row, widths)) for row in rows]
    for e in r["episodes"]:
        kind = "reject" if e["reject"] else "warn"  # warnings do not matter once an episode is rejected
        lines += [f"  episode {e['episode']}: {kind}: {'; '.join(e[kind])}"] if e[kind] else []
    s = r["summary"]
    lines.append(f"\n{r['rules']} rules: keep {s['kept']} of {s['episodes']} episodes ({s['kept_with_warnings']} with warnings), "
                 f"{s['usable_min']:.1f} usable minutes")  # fmt: skip
    if s["starts"]:
        spread = ", ".join(
            f"{n} {1e3 * x:.0f} x {1e3 * y:.0f} mm" for n, (x, y) in s["starts"]["range_m"].items()
        )
        lines.append(
            f"object starts: {s['starts']['different']} different of {s['starts']['episodes']}, range {spread}"
        )
    if s["session_min"]:
        lines.append(f"collection: {s['usable_per_hour']:.0f} usable demos per hour, {s['usable_time_share']:.0%} of the time in "
                     f"kept episodes ({len(s['sessions'])} session(s), {s['session_min']:.1f} min; first to last recorded "
                     f"frame, split at pauses over {MEASURE['session_gap_s'] / 60:g} min; "
                     "the clock is only comparable within one run)")  # fmt: skip
    return "\n".join(lines + [f"NOTE: {n}" for n in s["notes"]])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="piper-teleop quality", description=__doc__)
    parser.add_argument("dataset", type=Path, help="dataset directory; it is only read")
    parser.add_argument(
        "--clean", type=Path, metavar="OUT", help="write a copy without the rejected episodes"
    )
    parser.add_argument(
        "--rules", choices=RULES, default="basic", help="strict also rejects joint limits, contact, idle time, late frames and tracking loss"
    )
    parser.add_argument("--json", type=Path, metavar="PATH", help="write all measurements to this file")
    a = parser.parse_args(argv)
    if not (a.dataset / "meta" / "info.json").exists():
        parser.error(f"{a.dataset} is not a dataset (no meta/info.json); save at least one episode first")
    if a.clean and a.clean.exists():
        parser.error(f"{a.clean} already exists; choose a new folder")
    if a.clean and a.clean.resolve().is_relative_to(a.dataset.resolve()):
        parser.error("the clean copy must be outside the source dataset")
    try:
        result = assess(a.dataset, a.rules)
    except ValueError as e:
        parser.error(str(e))
    print(table(result))
    if a.json:
        a.json.write_text(json.dumps(_plain(result), indent=1))
    if a.clean:
        s = result["summary"]
        if not s["rejected"]:
            print("nothing to remove; no copy was written")
        elif not s["kept"]:
            print("every episode was rejected; no copy was written")
            return 1
        else:
            clean(a.dataset, a.clean, s["rejected"])
            print(f"wrote {s['kept']} episodes to {a.clean}; they are renumbered from 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
