"""Loads a recorded dataset back and checks that it is complete, evenly timed and in sync with its video."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from .camera import CONFIG_FILE, REPO_ID, child_env
from .config import load_config
from .scene import ARMS, ArmIndex, build_model

LAGS = range(-2, 3)  # frames
MOVING_RAD = 0.01  # a frame counts as moving when a joint of the arm turns more than this per frame
SYNC_FRAMES = 40  # moving frames used for the sync test
MAX_GAP = 1.5  # recording gap that is reported, in frame periods
ORIGIN_FILE = "augment.json"  # in the metadata of generated datasets: how they were made


def simulated_origin(root: Path) -> dict | None:
    """How the dataset was generated, or None when it was recorded in real time."""
    file = Path(root) / "meta" / ORIGIN_FILE
    origin = json.loads(file.read_text()) if file.exists() else {}
    return origin if origin.get("clock") == "simulated" else None


def check(root) -> dict:
    """Returns the measurements, with `problems` empty when the dataset is good."""
    with child_env(MUJOCO_GL="egl", HF_HUB_OFFLINE="1"), mp.get_context("spawn").Pool(1) as pool:
        result = pool.apply(_check, (Path(root),))
        pool.close()  # a clean exit; leaving the block would kill the worker and leak its semaphores
        pool.join()
    return result


def _check(root: Path) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    saved = root / "meta" / CONFIG_FILE
    cfg = load_config(str(saved) if saved.exists() else None, strict=False)
    dataset = LeRobotDataset(REPO_ID, root=root)
    table = dataset.hf_dataset.with_format("numpy")[:]
    episode, stamp = table["episode_index"], table["timestamp"].astype(float)
    wall = dataset.hf_dataset.data.column("wall_time").to_numpy()  # the numpy format above rounds to float32
    fps, n, problems = dataset.fps, len(episode), []

    if fps != cfg.timing.record_hz:
        problems.append(f"fps is {fps}, expected {cfg.timing.record_hz}")
    bad = [k for k, f in dataset.features.items() if f["dtype"].startswith("float") and not np.isfinite(table[k]).all()]
    if bad:
        problems.append(f"NaN or infinite values in {', '.join(bad)}")

    starts = np.flatnonzero(np.diff(episode, prepend=-1))
    index = np.arange(n) - np.repeat(starts, np.diff(starts, append=n))
    if (table["frame_index"] != index).any() or np.abs(stamp - index / fps).max() > 1e-4:
        problems.append("timestamps are not evenly spaced")

    videos = {key: _video_frames(root, dataset, key) for key in dataset.meta.video_keys}
    for key, (frames, spans_ok) in videos.items():
        if frames != n or not spans_ok:
            problems.append(f"{key} has {frames} frames, the table has {n}")

    simulated = simulated_origin(root) is not None
    timing = dict.fromkeys(("wall_rate_hz", "wall_gap_p99_ms", "wall_gap_max_ms", "wall_gaps_late"))
    if not simulated:
        timing = _wall_timing(np.diff(wall)[np.diff(episode) == 0], fps)
        if abs(timing["wall_rate_hz"] - fps) > 0.02 * fps:
            problems.append(f"recorded at {timing['wall_rate_hz']:.2f} Hz in wall time, expected {fps}")

    sync = _sync(cfg, dataset, table["observation.state"], episode)
    if sync["lag"]:
        problems.append(f"images and states are {sync['lag']} frames apart")
    return {
        "episodes": dataset.num_episodes, "frames": n, "fps": fps, "problems": problems,
        "video_frames": {k: v[0] for k, v in videos.items()},
        "clock": "simulated" if simulated else "wall", **timing, "sync": sync,
        "size_mb": sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e6,
    }  # fmt: skip


def _wall_timing(gaps: np.ndarray, fps: float) -> dict:
    return {
        "wall_rate_hz": float(1 / gaps.mean()) if len(gaps) and gaps.mean() > 0 else 0.0,
        "wall_gap_p99_ms": float(1e3 * np.percentile(gaps, 99)) if len(gaps) else 0.0,
        "wall_gap_max_ms": float(1e3 * gaps.max()) if len(gaps) else 0.0,
        "wall_gaps_late": int((gaps > MAX_GAP / fps).sum()),
    }


def _video_frames(root: Path, dataset, key: str) -> tuple[int, bool]:
    """Decoded frame count over all files of one camera, and whether each episode covers its own length."""
    import av

    total, spans_ok = 0, True
    files = set()
    for i in range(dataset.num_episodes):
        ep = dataset.meta.episodes[i]
        span = (ep[f"videos/{key}/to_timestamp"] - ep[f"videos/{key}/from_timestamp"]) * dataset.fps
        spans_ok &= abs(span - ep["length"]) < 0.1
        files.add(root / dataset.meta.get_video_file_path(i, key))
    for file in files:
        with av.open(str(file)) as video:
            total += sum(1 for _ in video.decode(video=0))
    return total, spans_ok


def _sync(cfg, dataset, states: np.ndarray, episode: np.ndarray) -> dict:
    """Shift of the recorded states that best explains the overhead video; positive when the images are late."""
    result = {"lag": None, "frames": 0, "error": {}}
    if "overhead" not in cfg.recording.cameras:
        return result | {"note": "no overhead camera"}
    n, reach = len(states), max(LAGS)
    joints = [i for i in range(states.shape[1]) if i % 7 != 6]
    speed = np.abs(np.diff(states[:, joints], axis=0, prepend=states[:1, joints])).max(axis=1)
    inner = np.arange(reach, n - reach)
    inner = inner[(episode[inner - reach] == episode[inner + reach]) & (speed[inner] > MOVING_RAD)]
    if len(inner) < 5:
        return result | {"note": "the arms hardly move, sync cannot be measured"}
    picked = inner[np.linspace(0, len(inner) - 1, min(SYNC_FRAMES, len(inner))).astype(int)]
    images = [dataset[int(i)]["observation.images.overhead"].numpy().transpose(1, 2, 0) * 255 for i in picked]
    error = lag_errors(cfg, images, states, picked)
    best = min(error, key=error.get)
    others = [e for lag, e in error.items() if lag != best]
    return result | {"lag": best, "frames": len(picked), "error": error, "margin": min(others) / error[best]}


def lag_errors(cfg, images, states: np.ndarray, picked) -> dict[int, float]:
    """Mean colour error on the arm pixels, between each image and the arms drawn at the state `lag` frames earlier."""
    import mujoco

    model = build_model(cfg, objects=False)
    data = mujoco.MjData(model)
    arms = [ArmIndex(model, name) for name in ARMS]
    h, w = images[0].shape[:2]
    colour, mask = mujoco.Renderer(model, h, w), mujoco.Renderer(model, h, w)
    mask.enable_segmentation_rendering()
    is_arm = np.array([model.body(model.geom_bodyid[g]).name.startswith(ARMS) for g in range(model.ngeom)] + [False])

    def draw(state):
        for arm, s in zip(arms, state.reshape(2, 7)):
            data.qpos[arm.q], data.qpos[arm.finger_q] = s[:6], [s[6] / 2, -s[6] / 2]
        mujoco.mj_forward(model, data)
        for r in (colour, mask):
            r.update_scene(data, "overhead")
        return colour.render().astype(np.float32), is_arm[mask.render()[..., 0]]

    total = dict.fromkeys(LAGS, 0.0)
    for image, i in zip(images, picked):
        drawn = {lag: draw(states[i - lag]) for lag in LAGS}
        area = np.any([m for _, m in drawn.values()], axis=0)  # same pixels for every lag, so errors compare fairly
        for lag, (rgb, _) in drawn.items():
            total[lag] += float(np.abs(rgb[area] - image[area]).mean()) / len(images)
    return total


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="piper-teleop check", description=__doc__)
    parser.add_argument("root", help="dataset directory")
    root = Path(parser.parse_args(argv).root)
    if not (root / "meta" / "info.json").exists():
        parser.error(f"{root} is not a dataset (no meta/info.json); save at least one episode first")
    r = check(root)
    sync = r["sync"]
    lag = sync.get("note") or f"best lag {sync['lag']} frames over {sync['frames']} moving frames (x{sync['margin']:.1f} better)"
    print(f"{r['episodes']} episodes, {r['frames']} frames at {r['fps']} fps, {r['size_mb']:.1f} MB")
    if r["clock"] == "simulated":
        print("timing: simulated, so the wall-clock rate was not tested")
    else:
        print(f"wall clock: {r['wall_rate_hz']:.2f} Hz, gap p99 {r['wall_gap_p99_ms']:.1f} ms, max {r['wall_gap_max_ms']:.1f} ms")
    print(f"image/state sync: {lag}")
    for problem in r["problems"]:
        print(f"PROBLEM: {problem}")
    print("dataset OK" if not r["problems"] else "dataset has problems")
    return int(bool(r["problems"]))


if __name__ == "__main__":
    raise SystemExit(main())
