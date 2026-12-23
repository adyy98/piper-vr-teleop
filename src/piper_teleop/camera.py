"""Camera process: renders the scene cameras, records the LeRobot dataset and makes the preview images.

It runs in its own process so that rendering and video encoding never delay the control loop.
"""

import contextlib
import logging
import multiprocessing as mp
import os
import queue
import signal
import threading
import time
import warnings
from collections import deque
from pathlib import Path

import numpy as np

from .scene import ARMS, build_model
from .tasks import TASKS

REPO_ID = "local/piper_vr_teleop"
ROBOT_TYPE = "agilex_piper_bimanual"
CONFIG_FILE = "teleop_config.yaml"  # written next to the dataset metadata, so checks can rebuild the scene
CAMERAS = {"overhead": "overhead", "wrist_left": "left_wrist", "wrist_right": "right_wrist"}  # dataset -> scene name
ENCODER = {"preset": "veryfast", "crf": 23}
ENCODER_THREADS = 2  # per camera
ENCODER_QUEUE = 60  # frames per camera; when full, rendering waits instead of dropping
STOP_TIMEOUT_S = 60.0

_JOINTS = [f"{a}_{j}" for a in ARMS for j in (*(f"joint{i}" for i in range(1, 7)), "gripper")]


def _poses(names) -> list[str]:
    return [f"{n}_{c}" for n in names for c in ("x", "y", "z", "qw", "qx", "qy", "qz")]


_ROW = {
    "observation.state": _JOINTS,  # measured; joints [rad], gripper opening [m]
    "action": _JOINTS,  # commanded in the same tick
    "observation.velocity": _JOINTS,
    "observation.ee_pose": _poses(ARMS),
    "action.ee_target": _poses(ARMS),  # followed by the IK
    "action.ee_target_raw": _poses(ARMS),  # the same before grasp help
    "assist": ["mode", *(f"{a}_pull" for a in ARMS)],  # 0 off, 1 cue, 2 pull; size of the correction [m]
    "holding": list(ARMS),  # fingers stopped on something
    "blocked": list(ARMS),  # collision avoidance: 0 none, 1 other arm, 2 own arm, 3 own base, 4 platform, 5 bin, 6 table
    "observation.vr": _poses(("head", *ARMS)),  # robot axes; zeros while untracked
    "observation.vr_tracked": ["head", *ARMS],
    "observation.vr_input": [f"{a}_{i}" for a in ARMS for i in ("grip", "trigger")],
    "engaged": list(ARMS),
    "wall_time": ["seconds"],
}


def row_features(cfg) -> dict:
    """Everything in a dataset row except the images. wall_time needs float64 to keep sub-millisecond precision."""
    rows = _ROW | {"observation.environment_state": _poses(TASKS[cfg.scene.task].objects)}  # simulation truth
    return {
        key: {"dtype": "float64" if key == "wall_time" else "float32", "shape": (len(names),), "names": names}
        for key, names in rows.items()
    }


def features(cfg) -> dict:
    """Full LeRobot feature definition: the row plus one video per camera."""
    shape = (cfg.recording.height, cfg.recording.width, 3)
    video = {"dtype": "video", "shape": shape, "names": ["height", "width", "channels"]}
    return row_features(cfg) | {f"observation.images.{name}": dict(video) for name in cfg.recording.cameras}


def empty_row(cfg) -> dict[str, np.ndarray]:
    return {key: np.zeros(f["shape"], f["dtype"]) for key, f in row_features(cfg).items()}


@contextlib.contextmanager
def child_env(**env):
    """Environment for a child started inside the block; MuJoCo picks its GL backend at import time."""
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        yield
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.update({k: v})


class CameraProcess:
    """Parent-side handle. No method waits for the child, except stop()."""

    def __init__(self, cfg, dataset_dir: Path | None, preview: bool):
        ctx = mp.get_context("spawn")
        self._inbox = ctx.Queue()
        self._events, self._child_events = ctx.Pipe(duplex=False)
        self._done = ctx.RawValue("q", 0)  # messages finished by the child, the only writer
        self._sent = 0
        self._dead = False
        self._backlog: list[tuple] = []  # events waiting for poll()
        self._process = ctx.Process(
            target=_main, args=(cfg, dataset_dir, preview, self._inbox, self._child_events, self._done), daemon=True
        )

    def start(self) -> None:
        with child_env(MUJOCO_GL="egl", HF_HUB_OFFLINE="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1"):
            self._process.start()
        self._child_events.close()  # so that a dead child reads as end-of-file

    def snapshot(self, qpos: np.ndarray, row: dict | None, t: float) -> None:
        """Queue one 30 Hz tick. Arrays are copied because the queue pickles them later, in a thread."""
        row = None if row is None else {k: np.array(v) for k, v in row.items()}
        self._send("snapshot", np.array(qpos), row, t)

    def begin(self, task: str) -> None:
        self._send("begin", task)

    def save(self) -> None:
        self._send("save")

    def discard(self) -> None:
        self._send("discard")

    @property
    def pending(self) -> int:
        return 0 if self._dead else self._sent - self._done.value

    def poll(self) -> list[tuple]:
        while not self._dead:
            try:
                if not self._events.poll():
                    break
                self._backlog.append(self._events.recv())
            except (EOFError, OSError):
                self._dead = True
                self._process.join(1)
                self._backlog.append(("error", f"camera process died (exit code {self._process.exitcode})"))
        events, self._backlog = self._backlog, []
        return events

    def stop(self) -> None:
        """Finish queued work and close the dataset. The last events stay available to poll()."""
        if self._process.pid is None:
            return
        self._send("stop")
        deadline, events = time.monotonic() + STOP_TIMEOUT_S, []
        while not self._dead and not (events and events[-1][0] == "stopped") and time.monotonic() < deadline:
            events += self.poll()
            time.sleep(0.005)
        self._backlog = [e for e in events if e[0] != "stopped"]
        self._process.join(5)
        if self._process.is_alive():
            self._process.kill()
            self._backlog.append(("error", "camera process did not stop in time; the last episode may be missing"))
        self._dead = True
        self._inbox.cancel_join_thread()  # nobody reads the queue any more

    def _send(self, *message) -> None:
        if not self._dead:
            self._sent += 1
            self._inbox.put(message)
        elif message[0] in ("begin", "save"):
            self._backlog.append(("error", "camera process is not running"))


# ---- child process ----


class _Recorder:
    """Writes episodes. The dataset is finalized after each one, so a crash can only lose the current episode."""

    def __init__(self, cfg, root: Path):
        import av
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        warnings.filterwarnings("ignore", message="Cannot enable progress bars")
        av.logging.set_libav_level(av.logging.ERROR)
        logging.getLogger("libav").setLevel(logging.ERROR)
        self.cfg, self.root, self.api, self.dataset = cfg, Path(root), LeRobotDataset, None
        # resume() does not remember these, so both paths need them
        self.options = {
            "rgb_encoder": RGBEncoderConfig(vcodec=cfg.recording.codec, **ENCODER),
            "encoder_threads": ENCODER_THREADS,
            "streaming_encoding": True,
            "encoder_queue_maxsize": ENCODER_QUEUE,
            "encoder_drop_on_full": False,
        }

    def begin(self, task: str) -> None:
        self.close()
        self.task, self.frames, wanted = task, 0, features(self.cfg)
        fps = self.cfg.timing.record_hz
        if (self.root / "meta" / "info.json").exists():
            dataset = self.api.resume(REPO_ID, root=self.root, **self.options)
            have = {k: tuple(dataset.features[k]["shape"]) for k in wanted if k in dataset.features}
            if dataset.fps != fps or have != {k: f["shape"] for k, f in wanted.items()}:
                dataset.finalize()
                raise ValueError(f"{self.root} was recorded with other settings; use a new dataset directory")
        else:
            if self.root.is_dir() and not any(self.root.iterdir()):
                self.root.rmdir()  # create() insists on making the directory itself
            dataset = self.api.create(REPO_ID, fps, wanted, root=self.root, robot_type=ROBOT_TYPE, **self.options)
            self._write_config()
        self.dataset = dataset

    def _write_config(self) -> None:
        import yaml

        (self.root / "meta" / CONFIG_FILE).write_text(yaml.safe_dump(self.cfg.raw, sort_keys=False))

    def add(self, row: dict, images: dict) -> None:
        frame = row | {f"observation.images.{k}": v for k, v in images.items()}
        self.dataset.add_frame(frame | {"task": self.task})
        self.frames += 1

    def save(self) -> tuple[int, int]:
        if not self.frames:
            self.close()
            raise ValueError("the episode has no frames")
        index = self.dataset.num_episodes
        self.dataset.save_episode()
        self.close()
        return index, self.frames

    def close(self) -> None:
        """Also throws away an episode that was not saved."""
        if self.dataset is not None:
            dataset, self.dataset = self.dataset, None
            if dataset.has_pending_frames():
                dataset.clear_episode_buffer()
            dataset.finalize()


class _Cameras:
    def __init__(self, cfg):
        import cv2
        import mujoco

        cv2.setNumThreads(1)  # its thread pool spins and would burn most of a core on small images
        self.cv2, self.mj, self.cfg = cv2, mujoco, cfg.recording
        self.model = build_model(cfg)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, cfg.recording.height, cfg.recording.width)
        self.render(self.model.qpos0)  # the first render uploads meshes and is slow

    def render(self, qpos: np.ndarray) -> dict[str, np.ndarray]:
        self.data.qpos[:] = qpos
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_camlight(self.model, self.data)
        images = {}
        for name in self.cfg.cameras:
            self.renderer.update_scene(self.data, CAMERAS[name])
            images[name] = self.renderer.render()
        return images

    def preview(self, images: dict) -> bytes:
        """Overhead on the left, the wrist views stacked on the right."""
        cv2 = self.cv2
        canvas = np.zeros((480, 960, 3), np.uint8)
        for name, x, y, w, h in (("overhead", 0, 0, 640, 480), ("wrist_left", 640, 0, 320, 240), ("wrist_right", 640, 240, 320, 240)):
            if name in images:
                canvas[y : y + h, x : x + w] = cv2.resize(images[name], (w, h), interpolation=cv2.INTER_AREA)
        quality = [cv2.IMWRITE_JPEG_QUALITY, self.cfg.preview_quality]
        return cv2.imencode(".jpg", canvas[..., ::-1], quality)[1].tobytes()


def _messages(inbox, done):
    """Yield messages in order. A snapshot that is not recorded is skipped when a newer one is waiting."""
    parent, waiting = mp.parent_process(), deque()
    while True:
        try:
            waiting.append(inbox.get_nowait() if waiting else inbox.get(timeout=1.0))
            continue
        except queue.Empty:
            if not waiting:
                if not parent.is_alive():
                    yield ("stop",), 0
                    return
                continue
        message = waiting.popleft()
        stale = message[0] == "snapshot" and message[2] is None and waiting and waiting[0][0] == "snapshot"
        if not stale:
            yield message, len(waiting)
        done.value += 1


def _send_events(outbox, pipe) -> None:
    with contextlib.suppress(BrokenPipeError):
        while (event := outbox.get()) is not None:
            pipe.send(event)


def _main(cfg, dataset_dir, preview, inbox, pipe, done) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C reaches the whole group; the parent stops us in order
    outbox = queue.Queue()
    sender = threading.Thread(target=_send_events, args=(outbox, pipe), daemon=True)  # a slow parent must not block us
    sender.start()
    recorder = None
    try:
        cameras = _Cameras(cfg)
        if dataset_dir is not None:
            recorder = _Recorder(cfg, dataset_dir)
        outbox.put(("ready",))
        _serve(cameras, recorder, preview, inbox, outbox, done)
    except Exception as e:
        outbox.put(("error", f"camera process failed: {e!r}"))
        raise
    finally:
        outbox.put(None)
        sender.join(5)


def _serve(cameras, recorder, preview, inbox, outbox, done) -> None:
    recording = False
    for (kind, *args), behind in _messages(inbox, done):
        try:
            if kind == "snapshot":
                qpos, row, _ = args
                record = recording and row is not None
                show = preview and not behind and outbox.empty()
                if not (record or show):
                    continue
                images = cameras.render(qpos)
                if record:
                    recorder.add(row, images)
                if show:
                    outbox.put(("preview", cameras.preview(images)))
            elif kind == "begin":
                if recorder is None:
                    raise ValueError("no dataset directory was given")
                recorder.begin(*args)
                recording = True
            elif kind == "save" and recording:
                recording = False
                outbox.put(("saved", *recorder.save()))
            elif kind == "discard" or (kind == "stop" and recording):
                recording = False
                if recorder:
                    recorder.close()
                outbox.put(("discarded",))
        except Exception as e:  # noqa: BLE001  keep the previews alive and let the operator see what went wrong
            recording = False
            outbox.put(("error", f"{kind}: {e}"))
            if recorder:
                with contextlib.suppress(Exception):
                    recorder.close()
        if kind == "stop":
            outbox.put(("stopped",))
            return
