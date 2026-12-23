"""Runs every test trajectory against a fresh server, through the real websocket, and checks the results."""

import argparse
import asyncio
import json
import math
import multiprocessing
import socket
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

SCENARIOS = Path(__file__).with_name("scenarios.yaml")
AIM_ERRORS_MM = (0, 5, 10, 15, 20, 25, 30)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for(port: int, process: subprocess.Popen, timeout: float = 40) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if process.poll() is not None:
            raise RuntimeError("server exited early; see server.log")
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise TimeoutError("server did not start; see server.log")


def run_scenario(name: str, spec: dict, out: str) -> dict:
    from .replay import run_replay
    from .report import check

    run_dir, port = Path(out) / name, _free_port()
    run_dir.mkdir(parents=True)
    command = [sys.executable, "-m", "piper_teleop.cli", "run", "--headless", "--once", "--run-dir", str(run_dir),
               "--port", str(port), "--set", "server.https_port=0"]  # fmt: skip
    for item in spec.get("set", []):
        command += ["--set", item]
    if not spec.get("cameras"):
        command.append("--no-cameras")
    with open(run_dir / "server.log", "w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            _wait_for(port, process)
            result = asyncio.run(
                run_replay(f"ws://127.0.0.1:{port}/ws", spec.get("trajectory", name), faults=spec.get("faults"))
            )
            process.wait(timeout=60)
        except Exception as e:  # noqa: BLE001 - a failed scenario is a result, not a crash of the evaluation
            process.kill()
            return {"name": name, "failures": [f"did not finish: {e!r}"], "report": None, "replay": None}
    report = json.loads((run_dir / "report.json").read_text())
    failures = check({**report, "replay": result}, spec.get("limits", {}))
    (run_dir / "replay.json").write_text(json.dumps(result, indent=1))
    return {"name": name, "failures": failures, "report": report, "replay": result}


def assist_trial(mode: str, error_mm: float, seed: int) -> dict:
    """One attempt at one cube by an operator who misjudges its position and does not correct."""
    import numpy as np

    from .config import load_config
    from .control import TeleopCore
    from .replay import Operator, lockstep

    overrides = [f"assist.mode={mode}", "scene.randomize=0.03", "scene.randomize_yaw=0.3"]
    core, miss = TeleopCore(load_config(overrides=overrides)), None
    core.rng = np.random.default_rng([seed, 5])  # the same start and the same error in both modes
    op = Operator("pick_place", aim_error=error_mm / 1e3, seed=seed)
    for _ in lockstep(op, core):
        if miss is None and op.trigger_to["right"]:
            gap = core.ee_measured("right").pos - core.object_poses()["red_cube"][0]
            miss = 1e3 * float(np.linalg.norm(gap))
        if op.outcome["grasps"]:
            break
    return {"mode": mode, "error_mm": error_mm, "seed": seed, "held": op.outcome["grasps"][0], "miss_mm": miss}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval of a success rate; stays inside 0..1 also for 0 or n successes."""
    p, d = k / n, 1 + z * z / n
    middle, half = (p + z * z / (2 * n)) / d, z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, middle - half), min(1.0, middle + half)


def sign_test(a: int, b: int) -> float:
    """Exact two-sided p value for a against b wins among the pairs that differ (McNemar)."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2**n)


def study_table(trials: list[dict]) -> list[str]:
    rate = lambda k, n: "{:.0f}% ({:.0f}-{:.0f})".format(*(100 * x for x in (k / n, *wilson(k, n))))
    lines = [
        (
            "| aim error mm | trials per mode | held, off (95% CI) | held, pull (95% CI) | only pull held "
            "| only off held | p | fingertip miss off / pull mm |"
        ),
        "|" + " --- |" * 8,
    ]
    for error in sorted({t["error_mm"] for t in trials}):
        off, pull = ({t["seed"]: t for t in trials if (t["error_mm"], t["mode"]) == (error, m)} for m in ("off", "pull"))
        n, wins = len(off), [sum(t["held"] for t in m.values()) for m in (off, pull)]
        helped = sum(pull[s]["held"] and not off[s]["held"] for s in off)
        hurt = sum(off[s]["held"] and not pull[s]["held"] for s in off)
        misses = [sum(t["miss_mm"] for t in m.values()) / n for m in (off, pull)]
        lines.append(
            f"| {error:g} | {n} | {rate(wins[0], n)} | {rate(wins[1], n)} | {helped} | {hurt} "
            f"| {sign_test(helped, hurt):.2g} | {misses[0]:.1f} / {misses[1]:.1f} |"
        )
    return lines


def assist_study(errors_mm: list[float], trials: int, jobs: int, out: str) -> int:
    cells = [(m, e, s) for e in errors_mm for s in range(trials) for m in ("off", "pull")]
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        write_study(list(pool.map(assist_trial, *zip(*cells), chunksize=4)), out)
    return 0


def write_study(results: list[dict], out: str) -> None:
    lines = [
        "# Does grasp help help?",
        "",
        ("A scripted operator reaches down for one cube, misses by a fixed distance in a random 3D direction, "
        "does not correct, closes and lifts. Every trial has its own cube start and error direction, "
        "and both modes get the same ones."),
        "",
        *study_table(results),
        "",
        ("Held = the cube came up, also when only its edge was gripped. The table stops the hand, "
        "so errors downwards cost little. "
        "The p value is an exact sign test on the pairs that differ. `cue` is not tested: it only shows a sign, "
        "and a script does not look at it. The pull uses exact object poses from the simulation, and a person "
        "would correct part of the error by eye, so this is not a measurement of people or of a real arm."),
    ]  # fmt: skip
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "trials.json").write_text(json.dumps(results, indent=0))
    Path(out, "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + f"\n\nTrials: {out}")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="piper-teleop eval", description=__doc__)
    p.add_argument("names", nargs="*", help="scenarios to run (default: all)")
    p.add_argument("--scenarios", default=str(SCENARIOS))
    p.add_argument("--out", help="default: a new folder in runs/")
    p.add_argument("--jobs", type=int, default=3, help="scenarios run at the same time")
    p.add_argument("--assist-study", action="store_true", help="instead: compare grasp help off and pull")
    p.add_argument("--trials", type=int, default=30, help="assist study: trials per mode and aim error")
    p.add_argument("--aim-errors", type=float, nargs="+", default=AIM_ERRORS_MM, metavar="MM")
    a = p.parse_args(argv)
    if a.assist_study:
        if a.names or a.trials < 1 or min(a.aim_errors) < 0:
            p.error("--assist-study takes no scenarios, at least 1 trial, and aim errors of 0 or more")
        return assist_study(a.aim_errors, a.trials, a.jobs, a.out or "runs/assist_study")
    a.out = a.out or f"runs/eval_{datetime.now():%Y%m%d_%H%M%S}"
    scenarios = yaml.safe_load(Path(a.scenarios).read_text())
    if unknown := set(a.names) - set(scenarios):
        p.error(f"unknown scenario: {', '.join(sorted(unknown))}; choose from {', '.join(scenarios)}")
    names = a.names or list(scenarios)
    with ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(run_scenario, names, [scenarios[n] for n in names], [a.out] * len(names)))

    lines = _table(results)
    Path(a.out, "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + f"\n\nReports: {a.out}")
    return 1 if any(r["failures"] for r in results) else 0


def _table(results: list[dict]) -> list[str]:
    lines = [
        (
            "| scenario | result | error mean / p95 mm | motion lag ms | latency p50 / p95 ms | IK failures "
            "| unreachable events | joint-limit hits | recoveries |"
        ),
        "|" + " --- |" * 9,
    ]
    for r in results:
        result = "pass" if not r["failures"] else "FAIL: " + "; ".join(r["failures"])
        if r["report"] is None or not r["report"]["engaged_s"]:
            lines.append(f"| {r['name']} | {result} |" + " |" * 7)
            continue
        whole, total = r["report"]["overall"], r["report"]["latency"]["total"]
        error, lag = whole["tracking"]["total"]["pos_mm"], whole["motion_lag_ms"]
        lines.append(
            f"| {r['name']} | {result} | {error['mean']:.1f} / {error['p95']:.1f} | {'-' if lag is None else f'{lag:.0f}'} "
            f"| {total['p50']:.1f} / {total['p95']:.1f} | {r['report']['ik']['failures']} "
            f"| {r['report']['ik']['unreachable_events']} | {whole['joint_limit_events']} | {r['replay']['recoveries']} |"
        )
    return lines
