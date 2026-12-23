"""Builds one small LeRobot dataset: first the recorded takes (video scaled down), then augmented episodes.

usage: generate.py SOURCE OUT TOTAL SPREAD YAW SEED [--keep-failed] [--jobs 2] [--dry]
The first N episodes of the result are the arm with N demos, so smaller sets are parts of larger ones.
"""

import argparse
import itertools
import json
import multiprocessing as mp
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

W, H = 224, 168  # policy image; drawn at 640 x 480 like the recordings, then scaled down


def trial(cfg, source, seed, i, keep, plain):
    from piper_teleop import augment

    if plain:  # the recorded motion, whatever the new object starts are
        augment.warp = lambda s, starts, near: (
            {k: v.copy() for k, v in s.pos.items()},
            {k: v.copy() for k, v in s.quat.items()},
        )
    from piper_teleop.control import TeleopCore

    if not keep:
        return augment.run_trial(cfg, source, seed, i)
    if not hasattr(TeleopCore, "true_success"):
        TeleopCore.true_success = TeleopCore.success
        TeleopCore.success = lambda self: setattr(TeleopCore, "seen", self.true_success()) or True
    r = augment.run_trial(cfg, source, seed, i)
    return r | {"task_done": bool(r["rows"]) and bool(TeleopCore.seen)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("total", type=int)
    p.add_argument("spread", type=float)
    p.add_argument("yaw", type=float)
    p.add_argument("seed", type=int)
    p.add_argument("--keep-failed", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--plain", action="store_true", help="do not adapt the motion; use with --keep-failed")
    p.add_argument("--recorded", type=int, nargs="*", help="recorded takes to copy; default all")
    a = p.parse_args()
    import cv2

    cv2.setNumThreads(1)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from piper_teleop import augment, camera
    from piper_teleop.config import load_config
    from piper_teleop.tasks import TASKS

    camera.ENCODER = {"preset": "veryfast", "crf": 20}
    camera.ENCODER_THREADS = 1
    cfg = load_config(
        str(a.source / "meta" / camera.CONFIG_FILE),
        [f"scene.randomize={a.spread}", f"scene.randomize_yaw={a.yaw}", "assist.mode=cue"],
        strict=False,
    )
    task = TASKS[cfg.scene.task]
    sources, skipped = augment.read_sources(a.source, cfg, task)
    print("sources", [s.episode for s in sources], "skipped", skipped, flush=True)
    small = lambda im: cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    log, n = [], 0
    if not a.dry:
        eyes = camera._Cameras(cfg)
        cfg.recording.width, cfg.recording.height = W, H
        cfg.raw["recording"] |= {"width": W, "height": H}
        rec = camera._Recorder(cfg, a.out)
        real = LeRobotDataset(camera.REPO_ID, root=a.source, video_backend="pyav")
        keys = list(camera.row_features(cfg))
        for e in range(real.num_episodes) if a.recorded is None else a.recorded:
            rec.begin(task.text)
            idx = np.flatnonzero(np.asarray(real.hf_dataset["episode_index"]) == e)
            for i in idx:
                f = real[int(i)]
                row = {
                    k: np.atleast_1d(f[k].numpy()).astype(np.float64 if k == "wall_time" else np.float32)
                    for k in keys
                }
                rec.add(
                    row,
                    {
                        c: small(
                            (f[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255)
                            .round()
                            .astype(np.uint8)
                        )
                        for c in cfg.recording.cameras
                    },
                )
            print("real", *rec.save(), flush=True)
            log.append({"episode": e, "kind": "recorded", "source_episode": e})
            n += 1
    else:
        n = 6
    t0, failed, tried = time.time(), Counter(), 0
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as pool:
        ids, waiting = itertools.count(), []
        while n < a.total:
            while len(waiting) < a.jobs + 1:
                i = next(ids)
                waiting.append(
                    pool.submit(trial, cfg, sources[i % len(sources)], a.seed, i, a.keep_failed, a.plain)
                )
            r = waiting.pop(0).result()
            rows = r.pop("rows")
            tried += 1
            if r["failure"] or not r.get("task_done", True):
                failed[f"{r['source_episode']}: {r['failure'] or 'task not done, kept'}"] += 1
            if r["failure"]:
                continue
            if not a.dry:
                assert shutil.disk_usage(a.out.parent).free > 1.7e9, "disk nearly full"
                rec.begin(task.text)
                for qpos, row in rows:
                    rec.add(row, {c: small(im) for c, im in eyes.render(qpos).items()})
                rec.save()
            log.append({"episode": n, "kind": "augmented", **r})
            n += 1
            if n % 10 == 0:
                print(n, tried, f"{time.time() - t0:.0f}s", dict(failed), flush=True)
        for w in waiting:
            w.cancel()
    print("attempts", tried, "failed", dict(failed), f"{time.time() - t0:.0f}s")
    if not a.dry:
        (a.out / "meta" / "augment.json").write_text(
            json.dumps(
                {
                    "source": a.source.name,
                    "clock": "simulated",
                    "spread_m": a.spread,
                    "yaw_rad": a.yaw,
                    "seed": a.seed,
                    "attempts": tried,
                    "failures": dict(failed),
                    "episodes": log,
                    "failed": [],
                    "note": augment.NOTE,
                },
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
