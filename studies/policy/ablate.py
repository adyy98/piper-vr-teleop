"""Two controls for the policy result. nearest50: replays the closest of the 50 training takes, no learning. blind: the policy sees the real arms, but the cubes drawn at their usual place.

usage: ablate.py DATA_DIR CHECKPOINT OUT_DIR
"""

import json
import multiprocessing as mp
import sys
from pathlib import Path

import evaluate as E
import numpy as np


def work(job):
    mode, ckpt, data, name, i, start = job
    import torch

    torch.set_num_threads(1)
    from piper_teleop.rollout import rollout

    key = (mode, ckpt)
    if key not in E._p:
        if mode == "nearest50":
            import pyarrow.parquet as pq

            keep = []
            for f in sorted(Path(data, "demos", "data").rglob("*.parquet")):
                t = pq.read_table(f, columns=["action", "observation.environment_state", "episode_index"])
                e = t["episode_index"].to_numpy()
                if e.min() >= 50:
                    break
                act, obj = (np.array(t[k].to_pylist()) for k in ("action", "observation.environment_state"))
                keep += [(obj[e == k][0], act[e == k]) for k in np.unique(e) if k < 50]
            assert len(keep) == 50
            E._p[key] = keep
        else:
            from model import Policy

            from piper_teleop.control import TeleopCore

            core = TeleopCore(E.config())
            idx = np.concatenate([np.arange(7) + core.model.joint(n).qposadr[0] for n in core.task.objects])
            E._p[key] = (Policy(ckpt, E.config(), "cpu"), idx, core.model.qpos0[idx].copy())
    if mode == "nearest50":
        want = np.concatenate([start[n][0][:2] for n in ("red_cube", "blue_cube")])
        a = min(E._p[key], key=lambda s: np.linalg.norm(s[0][[0, 1, 7, 8]] - want))[1]
        policy = lambda ob, k: a[min(k, len(a) - 2) :][:90]
    else:
        net, idx, usual = E._p[key]

        def policy(ob, k):
            q = ob.qpos.copy()
            q[idx] = usual
            return net(type(ob)(ob.state, q), k)

    r = rollout(E.config(), policy, start, 35, E.EXECUTE)
    return {"policy": mode, "set": name, "i": i, "cubes": sum(r["in_bin"].values()), **r}


if __name__ == "__main__":
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    S = E.starts()
    todo = [
        ("nearest50", "", sys.argv[1], s, i, st) for s in ("wide", "near") for i, st in enumerate(S[s])
    ] + [("blind", sys.argv[2], sys.argv[1], "wide", i, st) for i, st in enumerate(S["wide"][:60])]
    with mp.get_context("spawn").Pool(3) as pool:
        for r in pool.imap_unordered(work, todo):
            with open(out / f"{r['policy']}.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
    print("done", len(todo))
