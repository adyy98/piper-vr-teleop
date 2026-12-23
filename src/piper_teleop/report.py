"""Metrics of one run, computed from its telemetry: report.json, report.md and two plots."""

import argparse
import json
from pathlib import Path

import numpy as np

from .scene import ARMS, JOINT_SPEED

STAGES = {
    "total": ("raw", "meas"),
    "mapping": ("raw", "target"),
    "ik": ("target", "cmd"),
    "servo": ("cmd", "meas"),
}
LATENCIES = ("network", "queue", "compute")
MAX_LAG = 0.3  # largest motion lag searched [s]
MIN_SPEED = 0.05  # slower hand motion says nothing about lag [m/s]
MIN_LAG_TICKS = 60  # moving ticks needed for a lag estimate
MIN_PULL_MM = 0.5  # smaller corrections do not count as grasp help


def _stats(x: np.ndarray, percentiles=(50, 95)) -> dict:
    x = x[np.isfinite(x)]
    keys = ["mean", *(f"p{p}" for p in percentiles), "max"]
    if not len(x):
        return {"n": 0, **dict.fromkeys(keys)}
    return {
        "n": len(x),
        **dict(zip(keys, [float(x.mean()), *np.percentile(x, percentiles).tolist(), float(x.max())])),
    }


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between rows of unit quaternions [rad], from the chord so that small angles stay exact."""
    chord = np.minimum(np.linalg.norm(a - b, axis=1), np.linalg.norm(a + b, axis=1))
    return 4 * np.arcsin(np.clip(chord / 2, 0, 1))


def _events(x: np.ndarray) -> int:
    """Rising edges, counting a run that is already on at the first tick."""
    return int(x[:1].sum() + (x[1:] & ~x[:-1]).sum())


def _segments(mask: np.ndarray) -> list[slice]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [slice(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _lag_ticks(tel: dict, side: str, t: np.ndarray) -> np.ndarray:
    """Ticks that can show lag: the hand moves, the arm can follow, and the anchor has not slipped."""
    use = np.zeros(len(t), bool)
    raw = tel[f"{side}_raw"][:, :3]
    for seg in _segments(tel[f"{side}_engaged"]):
        slipped = np.flatnonzero(tel[f"{side}_slip"][seg])
        end = seg.start + int(slipped[0]) if len(slipped) else seg.stop
        i = np.arange(seg.start, end)
        if len(i) < 10:
            continue
        # speed over several ticks, because poses arrive slower than the control rate
        before, after = np.maximum(i - 4, seg.start), np.minimum(i + 4, end - 1)
        speed = np.linalg.norm(raw[after] - raw[before], axis=1) / (t[after] - t[before])
        use[i] = (speed > MIN_SPEED) & (t[i] + MAX_LAG <= t[end - 1])
    return use & ~tel[f"{side}_unreach"] & np.isfinite(raw).all(axis=1)


def _lag(t: np.ndarray, parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict:
    """Shift that best aligns arm and hand. parts: (tick times, hand positions, all arm positions)."""
    empty = _stats(np.empty(0))
    none = {
        "motion_lag_ms": None,
        "moving_mm": empty,
        "compensated_mm": empty,
        "lag_ticks": sum(len(p[0]) for p in parts),
    }
    if none["lag_ticks"] < MIN_LAG_TICKS:
        return none

    def error(shift):
        return np.concatenate(
            [
                np.linalg.norm(
                    np.column_stack([np.interp(at + shift, t, meas[:, k]) for k in range(3)]) - hand, axis=1
                )
                for at, hand, meas in parts
            ]
        )

    def best(shifts):
        return float(shifts[np.argmin([np.square(error(s)).mean() for s in shifts])])

    coarse = best(np.arange(0, MAX_LAG + 1e-9, 0.005))
    if coarse > MAX_LAG - 0.006:  # still improving at the edge of the search: no lag was found
        return none
    lag = best(np.arange(max(0, coarse - 0.005), coarse + 0.0051, 0.00025))
    return {
        **none,
        "motion_lag_ms": 1e3 * lag,
        "moving_mm": _stats(1e3 * error(0)),
        "compensated_mm": _stats(1e3 * error(lag)),
    }


def _grasp_help(pull: np.ndarray | None, mapping: np.ndarray | None) -> dict | None:
    """pull: correction added to the target [m], mapping: target - raw [m], both over engaged ticks."""
    if pull is None or not len(pull):
        return None
    size = 1e3 * np.linalg.norm(pull, axis=1)
    active = size > MIN_PULL_MM
    return {
        "share": float(active.mean()),
        "size_mm": _stats(size[active]),
        "mapping_without_mm": _stats(1e3 * np.linalg.norm(mapping - pull, axis=1)),
    }


def _arm(tel: dict, side: str, t: np.ndarray, singular: float) -> tuple[dict, dict]:
    """Metrics of one arm, and the raw samples that the overall numbers pool."""
    on = tel[f"{side}_engaged"]
    get = lambda key: tel[f"{side}_{key}"]
    share = lambda x: float(x[on].mean()) if on.any() else None
    errors = {}
    for stage, (a, b) in STAGES.items():
        a, b = get(a)[on], get(b)[on]
        errors[stage] = (
            1e3 * np.linalg.norm(a[:, :3] - b[:, :3], axis=1),
            np.degrees(_angle(a[:, 3:], b[:, 3:])),
        )
    pull = get("pull")[on] if f"{side}_pull" in tel else None  # older runs did not log it
    mapping = (get("target") - get("raw"))[on, :3]
    use = _lag_ticks(tel, side, t)
    lag_part = (t[use], get("raw")[use, :3], get("meas")[:, :3])

    limit = get("limit") & on[:, None]
    unreachable, singular_ticks, slip = get("unreach") & on, (get("sigma") < singular) & on, get("slip") & on

    # velocity of tick k needs tick k-1, acceleration needs k-2, all in one engagement
    q, dt = get("qcmd"), np.diff(t)[:, None]
    velocity = np.diff(q, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt[1:]
    v = np.abs(velocity[on[1:] & on[:-1]])
    a = np.abs(acceleration[on[2:] & on[1:-1] & on[:-2]])
    starts = np.array([s.start for s in _segments(on) if s.start > 0], int)
    first = np.concatenate([starts, np.minimum(starts + 1, len(t) - 1)])
    steps = np.abs(q[first] - q[first - 1]).max(axis=1) if len(first) else np.empty(0)
    peak = (v.max(axis=0) / JOINT_SPEED) if len(v) else None
    result = {
        "engaged_s": float(on.sum() * np.median(np.diff(t))),
        "engagements": _events(on),
        "tracking": _tracking(errors),
        "grasp_help": _grasp_help(pull, mapping),
        **_lag(t, [lag_part]),
        "ik": {
            "unreachable_ticks": int(unreachable.sum()),
            "unreachable_events": _events(unreachable),
            "unreachable_share": share(unreachable),
            "singular_ticks": int(singular_ticks.sum()),
            "singular_events": _events(singular_ticks),
            "singular_share": share(singular_ticks),
            "min_singular_value": float(get("sigma")[on].min()) if on.any() else None,
        },
        "joint_limits": {
            "events": sum(_events(x) for x in limit.T),
            "share": share(limit.any(axis=1)),
            "events_per_joint": [_events(x) for x in limit.T],
            "share_per_joint": [share(x) for x in limit.T],
        },
        "leash_slips": _events(slip),
        "smoothness": {
            "peak_speed_share": float(peak.max()) if peak is not None else None,
            "peak_speed_share_per_joint": peak.tolist() if peak is not None else None,
            "peak_acceleration": float(a.max()) if len(a) else None,
            "engage_step_deg": float(np.degrees(steps.max())) if len(steps) else None,
        },
    }
    return result, {"errors": errors, "lag": lag_part, "pull": pull, "mapping": mapping}


def _tracking(errors: dict) -> dict:
    return {stage: {"pos_mm": _stats(p), "rot_deg": _stats(r)} for stage, (p, r) in errors.items()}


def _overall(arms: dict, samples: dict, t: np.ndarray) -> dict:
    pooled = {
        stage: tuple(np.concatenate([s["errors"][stage][i] for s in samples.values()]) for i in (0, 1))
        for stage in STAGES
    }
    logged = [s for s in samples.values() if s["pull"] is not None]
    pull, mapping = (np.concatenate([s[k] for s in logged]) if logged else None for k in ("pull", "mapping"))
    worst = lambda key: max(
        (a["smoothness"][key] for a in arms.values() if a["smoothness"][key] is not None), default=None
    )
    return {
        "tracking": _tracking(pooled),
        "grasp_help": _grasp_help(pull, mapping),
        **_lag(t, [s["lag"] for s in samples.values()]),
        "joint_limit_events": sum(a["joint_limits"]["events"] for a in arms.values()),
        "leash_slips": sum(a["leash_slips"] for a in arms.values()),
        "smoothness": {k: worst(k) for k in ("peak_speed_share", "peak_acceleration", "engage_step_deg")},
    }


def _latency_ms(tel: dict) -> dict[str, np.ndarray]:
    parts = {
        n: 1e3 * tel[k][tel["new_msg"]] for n, k in zip(LATENCIES, ("lat_net", "lat_queue", "lat_compute"))
    }
    return {**parts, "total": sum(parts.values())}  # NaN when any part is unknown


def _load(run_dir: Path) -> tuple[dict, list, dict]:
    with np.load(run_dir / "telemetry.npz") as f:
        tel = {k: f[k] for k in f.files}
    return (
        tel,
        json.loads((run_dir / "events.json").read_text()),
        json.loads((run_dir / "meta.json").read_text()),
    )


def analyse(run_dir) -> dict:
    return _analyse(*_load(Path(run_dir)))


def _analyse(tel: dict, events: list, meta: dict) -> dict:
    t, wall = tel["t"], tel["wall"]
    if len(t) < 3:
        raise ValueError(f"only {len(t)} control ticks were logged; there is nothing to report")
    arms, samples = {}, {}
    for side in ARMS:
        arms[side], samples[side] = _arm(tel, side, t, meta["cfg"]["ik"]["singular_threshold"])
    engaged = np.any([tel[f"{s}_engaged"] for s in ARMS], axis=0)
    stats, elapsed = meta.get("server_stats", {}), float(wall[-1] - wall[0])
    states = tel["state"]
    return {
        "duration_s": float(t[-1] - t[0]),
        "engaged_s": float(engaged.sum() * np.median(np.diff(t))),
        "overall": _overall(arms, samples, t),
        "arms": arms,
        "latency": {k: _stats(v, (50, 95, 99)) for k, v in _latency_ms(tel).items()},
        "page": stats.get("page"),
        "ik": {
            "failures": int(tel["ik_fail"].sum()),
            "unreachable_events": sum(a["ik"]["unreachable_events"] for a in arms.values()),
            "unreachable_ticks": sum(a["ik"]["unreachable_ticks"] for a in arms.values()),
            "singular_ticks": sum(a["ik"]["singular_ticks"] for a in arms.values()),
            "time_ms": _stats(tel["ik_ms"][engaged], (50, 99)),
        },
        "loop": {
            "rate_hz": (len(t) - 1) / elapsed,
            "target_hz": meta["cfg"]["timing"]["control_hz"],
            "overruns": meta.get("overruns"),
            "time_ms": _stats(tel["loop_ms"], (50, 99)),
            "sim_wall_ratio": float(t[-1] - t[0]) / elapsed,
        },
        "messages": {"received": stats.get("frames"), "gaps": stats.get("gaps"), "bad": stats.get("bad")},
        "faults": _events(states == "fault"),
        "episodes": meta.get("episodes"),
        "events": events,
    }


def check(report: dict, limits: dict) -> list[str]:
    """Violated limits. A limit is a maximum, {min: x, max: y}, or true/false/text for an exact match."""
    failures = []
    for path, limit in limits.items():
        value = report
        for key in path.split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if isinstance(limit, (bool, str)):
            if value != limit:
                failures.append(f"{path} is {value}, expected {limit}")
            continue
        if value is None or isinstance(value, (dict, list, str)) or not np.isfinite(value):
            failures.append(f"{path} was not measured")
            continue
        bounds = limit if isinstance(limit, dict) else {"max": limit}
        if unknown := set(bounds) - {"min", "max"}:
            raise ValueError(f"{path}: unknown bound {sorted(unknown)}")
        if "max" in bounds and value > bounds["max"]:
            failures.append(f"{path} = {value:.4g}, limit {bounds['max']:g}")
        if "min" in bounds and value < bounds["min"]:
            failures.append(f"{path} = {value:.4g}, minimum {bounds['min']:g}")
    return failures


# ---- output ----


def _n(x, digits=1, scale=1.0) -> str:
    return "n/a" if x is None else f"{x * scale:.{digits}f}"


def _table(header: list[str], rows: list[list]) -> list[str]:
    line = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"
    return [line(header), line(["---"] * len(header)), *(line(r) for r in rows), ""]


def _markdown(r: dict, name: str) -> str:
    views = {**r["arms"], "both": r["overall"]}
    loop, messages, ik = r["loop"], r["messages"], r["ik"]
    out = [
        f"# Teleoperation report: {name}",
        "",
        (
            f"{r['duration_s']:.1f} s simulated, {r['engaged_s']:.1f} s with at least one arm engaged, "
            f"{r['faults']} faults, {r['episodes'] or 0} episodes recorded."
        ),
        "",
        "## Tracking error",
        "",
        (
            "Distance and angle between two poses at the same control tick, over engaged ticks. "
            "Total = exact mapping of the hand to simulated arm. Mapping = filter, leash, workspace box and grasp help. "
            "IK = target to commanded joints. Servo = commanded joints to simulated arm. "
            "The stages can cancel out, so they do not add up to the total. "
            "Grasp help moves the arm away from the hand on purpose, so it raises the total and mapping errors."
        ),
        "",
    ]
    rows = []
    for view, a in views.items():
        for stage, e in a["tracking"].items():
            p, q = e["pos_mm"], e["rot_deg"]
            rows.append(
                [
                    view,
                    stage,
                    *(_n(p[k]) for k in ("mean", "p50", "p95", "max")),
                    *(_n(q[k]) for k in ("mean", "p50", "p95", "max")),
                ]
            )
    out += _table(["arm", "stage", "mean mm", "p50", "p95", "max", "mean deg", "p50", "p95", "max"], rows)
    out += [
        (
            "Motion lag = shift that best aligns the arm with the hand, while the hand moves faster than "
            f"{MIN_SPEED:g} m/s, before any leash slip, and with the target reachable. "
            ""
            "Moving error = total position error over those ticks; compensated error = the same without lag. "
            "Both poses are logged at the end of a tick, so up to one control period of delay is missing."
        ),
        "",
    ]
    out += _table(
        ["arm", "motion lag ms", "moving mean mm", "p95", "compensated mean mm", "p95", "max", "leash slips"],
        [
            [
                v,
                _n(a["motion_lag_ms"]),
                *(_n(a["moving_mm"][k]) for k in ("mean", "p95")),
                *(_n(a["compensated_mm"][k]) for k in ("mean", "p95", "max")),
                a["leash_slips"],
            ]
            for v, a in views.items()
        ],
    )
    if r["overall"]["leash_slips"]:
        out += [
            (
                "After a leash slip the hand and arm keep an offset until the clutch is reopened. "
                "The total and mapping errors include it."
            ),
            "",
        ]
    out += ["![tracking error](tracking.png)", "", "## Grasp help", ""]
    if r["overall"]["grasp_help"] is None:
        out += ["Not measured: this run has no engaged ticks with a logged correction.", ""]
    else:
        out += [
            (
                f"Time pulling = share of engaged time with a correction above {MIN_PULL_MM:g} mm, "
                "also while an object is held, when the correction stays fixed. "
                "The last two columns are the mapping error without the pull."
            ),
            "",
        ]
        helps = [(v, a["grasp_help"]) for v, a in views.items() if a["grasp_help"]]
        out += _table(
            ["arm", "time pulling %", "pull mean mm", "p95", "max", "other mapping mean mm", "p95"],
            [
                [
                    v,
                    _n(h["share"], 1, 100),
                    *(_n(h["size_mm"][k]) for k in ("mean", "p95", "max")),
                    *(_n(h["mapping_without_mm"][k]) for k in ("mean", "p95")),
                ]
                for v, h in helps
            ],
        )
    out += [
        "## Latency",
        "",
        (
            "From pose sent to joint command, per message. Network includes the clock offset "
            "estimate. Queue = waiting for the next control tick. Compute = mapping and IK. "
            "**Not included:** headset tracking, the servo (see motion lag), rendering and the display."
        ),
        "",
    ]
    out += _table(
        ["ms", "p50", "p95", "p99", "max", "messages"],
        [[k, *(_n(v[p], 2) for p in ("p50", "p95", "p99", "max")), v["n"]] for k, v in r["latency"].items()],
    )
    if not r["latency"]["total"]["n"]:
        out += ["The total was not measured: no message arrived while the clock offset was known.", ""]
    if page := r["page"]:
        names = {
            "shown": "display time of the arm minus that of the hand pose it follows",
            "sent": "pose sent to arm displayed", "down": "simulator to page", "wait": "page to start of the next frame",
            "ahead": "start of the frame to display", "frame": "frame interval", "work": "page script per frame",
        }  # fmt: skip
        out += [
            (
                f"In the headset, medians of {page['seconds']} one-second reports. Display times are "
                f"{'the ones the browser predicts' if page.get('predicted') else 'NOT known; frame start is used instead'}. "
                f"{page.get('dropped', 0):.0f} of {page.get('frames', 0):.0f} frames dropped. The servo lag comes on top."
            ),
            "",
        ]
        rows = [[text, *(_n(page.get(f"{k}_{p}"), 1) for p in ("mean", "p50", "p95"))] for k, text in names.items()]
        out += _table(["ms", "mean", "p50", "p95"], rows)
    out += [
        "![latency](latency.png)",
        "",
        "## Inverse kinematics and joint limits",
        "",
        (
            f"Solver failures: **{ik['failures']}**. Time with mapping: p50 {_n(ik['time_ms']['p50'], 2)} ms, "
            f"p99 {_n(ik['time_ms']['p99'], 2)} ms."
        ),
        (
            "Unreachable = the solved pose misses the target by more than the configured distance. "
            "Singular = smallest singular value below the damping threshold. "
            "Joint limit = a commanded joint is at its limit; each time it gets there is one event."
        ),
        "",
    ]
    out += _table(
        [
            "arm",
            "unreachable events",
            "time %",
            "singular events",
            "time %",
            "joint limit events",
            "time %",
            "joints hit",
        ],
        [
            [
                s,
                a["ik"]["unreachable_events"],
                _n(a["ik"]["unreachable_share"], 1, 100),
                a["ik"]["singular_events"],
                _n(a["ik"]["singular_share"], 1, 100),
                a["joint_limits"]["events"],
                _n(a["joint_limits"]["share"], 1, 100),
                ", ".join(
                    f"J{i + 1}: {n}x, {_n(share, 1, 100)}%"
                    for i, (n, share) in enumerate(
                        zip(a["joint_limits"]["events_per_joint"], a["joint_limits"]["share_per_joint"])
                    )
                    if n
                )
                or "none",
            ]
            for s, a in r["arms"].items()
        ],
    )
    out += [
        "## Smoothness",
        "",
        (
            "Commanded joint motion while engaged. Peak speed is a share of the Piper joint rating. "
            "Engage step = largest joint step in the first two ticks after engaging; near 0: no jump."
        ),
        "",
    ]
    out += _table(
        ["arm", "engagements", "peak speed %", "peak acceleration rad/s²", "engage step deg"],
        [
            [
                s,
                a["engagements"],
                _n(a["smoothness"]["peak_speed_share"], 0, 100),
                _n(a["smoothness"]["peak_acceleration"], 0),
                _n(a["smoothness"]["engage_step_deg"], 3),
            ]
            for s, a in r["arms"].items()
        ],
    )
    out += ["## Control loop and messages", ""]
    out += _table(
        [
            "loop rate Hz",
            "target",
            "stalls",
            "loop time p99 ms",
            "sim / wall time",
            "messages",
            "gaps",
            "bad",
        ],
        [
            [
                _n(loop["rate_hz"], 2),
                loop["target_hz"],
                loop["overruns"],
                _n(loop["time_ms"]["p99"], 2),
                _n(loop["sim_wall_ratio"], 4),
                messages["received"],
                messages["gaps"],
                messages["bad"],
            ]
        ],
    )
    if r["events"]:
        out += ["## Events", "", *(f"- {e['t']:.2f} s: {e['text']}" for e in r["events"][:40])]
        if len(r["events"]) > 40:
            out.append(f"- and {len(r['events']) - 40} more in events.json")
    out += ["", "All numbers come from a simulated arm. They do not show how a real Piper tracks."]
    return "\n".join(out) + "\n"


INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"left": "#257de0", "right": "#f47230"}


def _figure(rows: int, cols: int, size, **kw):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, cols, squeeze=False, **kw)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.title.set_color(INK)
    return fig, axes


def _plot_tracking(tel: dict, path: Path) -> None:
    fig, axes = _figure(len(STAGES), 1, (9, 8), sharex=True)
    titles = {
        "total": "Total: hand to simulated arm",
        "mapping": "Mapping: filter, leash, workspace box, grasp help",
        "ik": "IK: target to commanded joints",
        "servo": "Servo: commanded joints to simulated arm",
    }
    for ax, (stage, (a, b)) in zip(axes.flat, STAGES.items()):
        for side in ARMS:
            error = 1e3 * np.linalg.norm(tel[f"{side}_{a}"][:, :3] - tel[f"{side}_{b}"][:, :3], axis=1)
            error[~tel[f"{side}_engaged"]] = np.nan  # leaves a gap while the clutch is open
            ax.plot(tel["t"], error, color=COLORS[side], linewidth=1.5, label=f"{side} arm")
        ax.set_title(titles[stage], loc="left", fontsize=10)
        ax.set_ylabel("mm", color=MUTED, fontsize=9)
        ax.set_ylim(0, max(1.0, ax.get_ylim()[1]))  # keeps numerical noise from filling the panel
    axes[-1, 0].set_xlabel("simulation time [s]", color=MUTED, fontsize=9)
    fig.suptitle("Position error while engaged", x=0.01, ha="left", color=INK, fontsize=12)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside upper right",
        ncols=2,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
    )
    fig.savefig(path, dpi=130)


def _plot_latency(tel: dict, path: Path) -> None:
    fig, axes = _figure(1, 4, (11, 3.2), sharey=True)
    for ax, (name, x) in zip(axes.flat, _latency_ms(tel).items()):
        x = x[np.isfinite(x)]
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_xlabel("ms", color=MUTED, fontsize=9)
        if not len(x):
            ax.text(0.5, 0.5, "not measured", ha="center", color=MUTED, transform=ax.transAxes)
            continue
        low, high = min(0.0, x.min()), max(np.percentile(x, 99.5), 0.1)
        ax.hist(
            x,
            bins=np.linspace(low, high, 41),
            weights=np.full(len(x), 100 / len(x)),
            color=COLORS["left"],
            rwidth=0.85,
        )
        p95 = np.percentile(x, 95)
        ax.axvline(p95, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)))
        ax.annotate(
            f"p95 {p95:.1f} ms",
            (p95, 1),
            xycoords=("data", "axes fraction"),
            xytext=(-4, 0),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=9,
            color=INK,
        )
    axes[0, 0].set_ylim(0, 1.15 * axes[0, 0].get_ylim()[1])  # room for the labels
    axes[0, 0].set_ylabel("% of messages", color=MUTED, fontsize=9)
    fig.suptitle(
        "Latency from pose sent to joint command (top 0.5% not drawn)",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=12,
    )
    fig.savefig(path, dpi=130)


def write_report(run_dir) -> dict:
    run_dir = Path(run_dir)
    tel, events, meta = _load(run_dir)
    report = _analyse(tel, events, meta)
    (run_dir / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False))
    (run_dir / "report.md").write_text(_markdown(report, run_dir.resolve().name))
    _plot_tracking(tel, run_dir / "tracking.png")
    _plot_latency(tel, run_dir / "latency.png")
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="piper-teleop report", description=__doc__)
    p.add_argument("run_dir", type=Path, help="folder written by `piper-teleop run`")
    run_dir = p.parse_args(argv).run_dir
    if not (run_dir / "telemetry.npz").is_file():
        p.error(f"{run_dir} holds no telemetry.npz")
    write_report(run_dir)
    print((run_dir / "report.md").read_text())
    return 0
