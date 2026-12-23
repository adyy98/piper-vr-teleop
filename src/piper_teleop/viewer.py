"""Optional desktop window: the MuJoCo viewer in its own process, showing the newest state."""

import multiprocessing as mp
import os
import signal
import time

import numpy as np

from .camera import child_env
from .scene import build_model

MAX_QPOS = 256
RATE_HZ = 60


class ViewerProcess:
    def __init__(self, cfg):
        ctx = mp.get_context("spawn")
        # Plain shared memory without locks: a torn frame is harmless, a blocked control loop is not.
        self._qpos = ctx.RawArray("d", MAX_QPOS)
        self._count = ctx.RawValue("q", 0)
        self._quit = ctx.RawValue("b", 0)
        self._process = ctx.Process(target=_main, args=(cfg, self._qpos, self._count, self._quit), daemon=True)

    def start(self) -> None:
        with child_env(MUJOCO_GL="glfw"):
            self._process.start()

    def update(self, qpos: np.ndarray) -> None:
        np.frombuffer(self._qpos)[: len(qpos)] = qpos
        self._count.value += 1

    def stop(self) -> None:
        self._quit.value = 1
        if self._process.pid is not None:
            self._process.join(3)
            if self._process.is_alive():
                self._process.kill()

    @property
    def alive(self) -> bool:
        return self._process.is_alive()


def _main(cfg, shared, count, quit_flag) -> None:
    import mujoco
    import mujoco.viewer

    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent decides when to stop
    model = build_model(cfg)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = model.camera("operator").id
    qpos, seen, parent = np.frombuffer(shared), 0, mp.parent_process()
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        # A free camera with the same view as the fixed "operator" one, so the mouse can still move it.
        forward = -data.cam_xmat[camera].reshape(3, 3)[:, 2]
        with viewer.lock():
            viewer.cam.distance = 1.1
            viewer.cam.lookat[:] = data.cam_xpos[camera] + 1.1 * forward
            viewer.cam.azimuth = np.degrees(np.arctan2(forward[1], forward[0]))
            viewer.cam.elevation = np.degrees(np.arcsin(forward[2]))
        while viewer.is_running() and not quit_flag.value and parent.is_alive():
            if count.value != seen:
                seen = count.value
                with viewer.lock():
                    data.qpos[:] = qpos[: model.nq]
                    mujoco.mj_forward(model, data)
                viewer.sync()
            time.sleep(1 / RATE_HZ)
    os._exit(0)  # skips interpreter teardown, which can crash while the viewer thread is still closing
