"""Closed-loop test: evaluate.py CKPT... --out DIR [--sets near wide far] [--jobs N]. One JSON line per rollout; finished rollouts are skipped.

CKPT may also be `still`, or `nearest:DATASET` (open-loop replay of the take whose cubes started closest; reads object poses, so it is a reference, not a policy).
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
from arms import EXECUTE

HERE, _p = Path(__file__).parent, {}
SETS = {
    "near": (100, 0.0, 0.03, 0.2),
    "wide": (100, 0.03, 0.06, 0.3),
    "far": (50, 0.06, 0.08, 0.3),
    "dev": (20, 0.0, 0.06, 0.3),
}  # count, inner, outer [m], yaw


def config():
    from piper_teleop.config import load_config

    return load_config(str(HERE / "teleop_config.yaml"), ["assist.mode=off"], strict=False)


def starts():
    """The fixed test list; written once, then only read."""
    path = HERE / "starts.json"
    if not path.exists():
        from piper_teleop.control import TeleopCore
        from piper_teleop.rollout import random_starts

        core = TeleopCore(config())
        path.write_text(
            json.dumps(
                {
                    s: [
                        {
                            n: [p.tolist(), q.tolist()]
                            for n, (p, q) in random_starts(
                                core, np.random.default_rng([77, j, i]), lo, hi, yaw
                            ).items()
                        }
                        for i in range(c)
                    ]
                    for j, (s, (c, lo, hi, yaw)) in enumerate(SETS.items())
                }
            )
        )
    return json.loads(path.read_text())


def work(job):
    ckpt, tag, name, i, start, seconds, execute, device = job
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    from piper_teleop.rollout import rollout

    if ckpt not in _p:
        _p.clear()
        if ckpt == "still":
            _p[ckpt] = None
        elif ckpt.startswith("nearest:"):
            import pyarrow.parquet as pq

            t = [
                pq.read_table(f, columns=["action", "observation.environment_state", "episode_index"])
                for f in sorted((Path(ckpt[8:]) / "data").rglob("*.parquet"))
            ]
            cat = lambda k: np.concatenate([np.array(x[k].to_pylist()) for x in t])
            e, act, obj = cat("episode_index").ravel(), cat("action"), cat("observation.environment_state")
            _p[ckpt] = [(obj[e == k][0], act[e == k]) for k in range(6)]
        else:
            from model import Policy

            _p[ckpt] = Policy(ckpt, config(), device)
    policy = _p[ckpt]
    if ckpt == "still":
        hold = np.tile([*config().scene.home, 0.07], 2)[None].repeat(90, 0)
        policy = lambda ob, k: hold
    elif ckpt.startswith("nearest:"):
        want = np.concatenate([start[n][0][:2] for n in ("red_cube", "blue_cube")])
        a = min(_p[ckpt], key=lambda s: np.linalg.norm(s[0][[0, 1, 7, 8]] - want))[1]
        policy = lambda ob, k: a[min(k, len(a) - 2) :][:90]
    t0 = time.time()
    r = rollout(config(), policy, start, seconds, execute)
    return {
        "policy": tag,
        "set": name,
        "i": i,
        "cubes": sum(r["in_bin"].values()),
        **r,
        "wall_s": round(time.time() - t0, 1),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sets", nargs="+", default=["near", "wide", "far"])
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--seconds", type=float, default=35)
    p.add_argument("--execute", type=int, default=EXECUTE)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    todo, lists = [], starts()
    for c in a.ckpt:
        tag = c.split(":")[0] if ":" in c or c == "still" else Path(c).parent.name
        tag += "" if a.execute == EXECUTE else f"_x{a.execute}"
        f = a.out / f"{tag}.jsonl"
        have = (
            {(r["set"], r["i"]) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
        )
        todo += [
            (c, tag, s, i, st, a.seconds, a.execute, a.device)
            for s in a.sets
            for i, st in enumerate(lists[s][: a.limit])
            if (s, i) not in have
        ]
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for r in pool.imap_unordered(work, todo):
            with open(a.out / f"{r['policy']}.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
    print("evaluated", len(todo), "rollouts")


if __name__ == "__main__":
    main()
