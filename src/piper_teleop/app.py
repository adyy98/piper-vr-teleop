"""Real-time application: runs the control core on a fixed clock and connects it to the outside world."""

import gc
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import rows
from .camera import CameraProcess
from .control import TeleopCore
from .protocol import Pose
from .quality import LiveCheck
from .scene import ARMS, GRIPPER_MAX
from .server import PoseServer
from .telemetry import Telemetry

IDENTITY = np.array([1.0, 0, 0, 0])
SHOWN_FAULTS = 2  # more do not fit the label in the headset


class App:
    def __init__(self, cfg, *, run_dir=None, dataset=None, viewer=False, cameras=True, once=False, task=None):
        self.cfg, self.once = cfg, once
        self.run_dir = Path(run_dir or f"runs/{datetime.now():%Y%m%d_%H%M%S}")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.core = TeleopCore(cfg)
        self.task = task or self.core.task.text
        self.telemetry = Telemetry(cfg)
        self.home = {n: self.core.ik.ee(n) for n in ARMS}
        self.server = PoseServer(cfg, self.core.model, self.home, self.run_dir / "session.jsonl")
        self.camera = CameraProcess(cfg, Path(dataset) if dataset else None, preview=True) if cameras or dataset else None
        self.viewer = None
        if viewer:
            from .viewer import ViewerProcess

            self.viewer = ViewerProcess(cfg)
        self.can_record = dataset is not None
        self.recording = self.saving = self.camera_ready = False
        self.episodes, self.frames, self.record_error = 0, 0, None
        self.moved = False  # an arm was driven in this episode
        self.live, self.faults = None, []  # quality of the running episode, and what is wrong with the last one
        self.last_result: dict | None = None
        self.latency_ms, self.last_seq, self.overruns, self.running = None, -1, 0, True

    # ---- recording ----

    def event(self, text: str) -> None:
        self.telemetry.events.append({"t": round(float(self.core.data.time), 3), "text": text})
        print(f"[{self.core.data.time:8.2f}] {text}", flush=True)

    def _buttons(self, pressed: frozenset) -> None:
        if "record" in pressed:
            if not self.can_record:
                self.event("recording is off; start with --dataset DIR")
            elif self.recording:
                self.finish_episode()
            elif self.core.supervisor.scene:
                self._result("rejected", "the arms are moving home; try again when they are there")
                self.event("recording refused: the arms are moving home")
            elif self.saving or not self.camera_ready:
                self.event("still saving; try again in a moment" if self.saving else "cameras are still loading")
            else:
                self.camera.begin(self.task)
                self.recording, self.moved, self.frames = True, False, 0
                self.live = LiveCheck(self.cfg.timing.record_hz)
                self.event("recording")
        if "scene_reset" in pressed and self.recording:
            self.discard("objects were reset")

    def finish_episode(self) -> None:
        """Save, unless the episode is an accidental one: too short, or no arm was moved."""
        seconds = self.frames / self.cfg.timing.record_hz
        if not self.moved or seconds < self.cfg.recording.min_seconds:
            self.discard("no arm was moved" if not self.moved else "too short", "rejected")
            return
        done = self.core.success()
        self.faults = [*([] if done else ["task not complete"]), *self.live.faults()]
        self.camera.save()
        self.recording, self.saving = False, True
        self.event(f"episode finished, {self.frames} frames, task {'complete' if done else 'NOT complete'}")
        if self.faults:
            self.event(f"fails the strict rules: {', '.join(self.faults)}")

    def discard(self, why: str, result: str = "discarded") -> None:
        self.camera.discard()
        self.recording = False
        self._result(result, why)
        self.event(f"episode {result}: {why}")

    def _result(self, result: str, reason: str) -> None:
        n = self.last_result["n"] + 1 if self.last_result else 1
        self.last_result = {"result": result, "reason": reason, "n": n}

    def _camera_events(self) -> None:
        for kind, *args in self.camera.poll():
            if kind == "preview":
                self.server.publish_preview(args[0])
            elif kind == "ready":
                self.camera_ready = True
                self.event("cameras ready")
            elif kind == "saved":
                self.saving, self.episodes = False, self.episodes + 1
                more = len(self.faults) - SHOWN_FAULTS
                self._result("saved", ", ".join(self.faults[:SHOWN_FAULTS]) + (f", +{more} more" if more > 0 else ""))
                self.event(f"episode {args[0]} saved, {args[1]} frames")
            elif kind == "error":
                self.recording = self.saving = False
                self.record_error = args[0]
                self.event(f"recorder error: {args[0]}")

    # ---- outputs ----

    @staticmethod
    def _pose_message(pose: Pose | None) -> dict | None:
        return pose and {"p": pose.pos.tolist(), "q": pose.quat.tolist()}

    def _state_message(self) -> dict:
        core, sup, d = self.core, self.core.supervisor, self.core.data
        arms = {}
        for n in ARMS:
            pose = core.ee_measured(n)
            arms[n] = {
                "engaged": sup.held[n], "p": pose.pos.tolist(), "q": pose.quat.tolist(),
                "gripper": core.maps[n].gripper, "slip": core.slip[n], "unreachable": core.unreachable[n],
                "contact": core.maps[n].contact, "target": self._pose_message(core.goal[n]), **core.help.message(n),
                "at_limit": [int(i) + 1 for i in np.flatnonzero(core.ik.at_limit(n, self.cfg.metrics.limit_eps))],
                "singular": core.ik.sigma[n] < self.cfg.ik.singular_threshold, "blocked": core.ik.blocked[n],
            }  # fmt: skip
        return {
            "type": "state", "t": d.time, "state": sup.state.value, "reason": sup.reason, "yaw": sup.yaw,
            "scale": sup.scale, "arms": arms, "objects": {n: {"p": p.tolist(), "q": q.tolist()} for n, (p, q) in core.object_poses().items()},
            "assist": core.help.mode, "task": self.task, "latency_ms": self.latency_ms,
            "rec": {"available": self.can_record and self.camera_ready, "on": self.recording,
                    "episodes": self.episodes, "frames": self.frames, "saving": self.saving,
                    "seconds": self.frames / self.cfg.timing.record_hz, "last": self.last_result, "error": self.record_error},
            "bodies": np.hstack([d.xpos, d.xquat]).round(5).ravel().tolist(),
        }  # fmt: skip

    def _log(self, frame, start: float, sent: float, wall: float) -> None:
        core, values = self.core, {}
        new = frame is not None and frame.seq != self.last_seq
        if new:
            self.last_seq = frame.seq
            offset = self.server.clock_offset
            net = frame.t_recv - (frame.t_client + offset) if offset is not None else np.nan
            queue, compute = start - frame.t_recv, sent - start
            values |= {"lat_net": net, "lat_queue": queue, "lat_compute": compute}
            total = 1e3 * (net + queue + compute)
            if np.isfinite(total):
                self.latency_ms = round(total if self.latency_ms is None else 0.95 * self.latency_ms + 0.05 * total, 2)
        values |= {"t": core.data.time, "wall": wall, "ik_fail": not core.ik_ok, "ik_ms": 1e3 * (sent - start), "new_msg": new}
        for n in ARMS:
            arm, mapper, d = core.arms[n], core.maps[n], core.data
            opening = (d.qpos[arm.finger_q[0]] - d.qpos[arm.finger_q[1]]) / (2 * GRIPPER_MAX)
            row = {
                "engaged": core.supervisor.held[n], "raw": rows.flat(mapper.raw_target), "target": rows.flat(core.goal[n]),
                "cmd": rows.flat(core.ik.ee(n)), "meas": rows.flat(core.ee_measured(n)), "qcmd": core.ik.q(n),
                "qmeas": d.qpos[arm.q], "sigma": core.ik.sigma[n], "slip": core.slip[n],
                "limit": core.ik.at_limit(n, self.cfg.metrics.limit_eps), "unreach": core.unreachable[n],
                "grip_cmd": mapper.gripper, "grip_meas": 1 - opening, "pull": core.help.offset[n],
                "blocked": rows.block_code(core, n),
            }  # fmt: skip
            values |= {f"{n}_{k}": v for k, v in row.items()}
        values["loop_ms"] = 1e3 * (time.perf_counter() - wall)
        self.telemetry.add(core.supervisor.state.value, values)

    # ---- main loop ----

    def run(self) -> Path:
        cfg, core = self.cfg, self.core
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "running", False))
        core.start()
        self.server.start()
        for part in (self.camera, self.viewer):
            if part:
                part.start()
        print(f"Desktop view: http://localhost:{self.server.http_port}   run folder: {self.run_dir}", flush=True)
        sys.setswitchinterval(0.0005)  # lets the server thread hand over new poses quickly
        gc.collect()
        gc.freeze()
        record_every = cfg.timing.control_hz // cfg.timing.record_hz
        state_every = max(1, cfg.timing.control_hz // cfg.server.state_hz)
        dt, tick, begin = core.dt, 0, time.perf_counter()
        deadline = begin
        try:
            while self.running and not (self.once and self.server.had_pose_client and not self.server.pose_connected and not self.saving):
                deadline += dt
                now = time.perf_counter()
                if now < deadline:
                    time.sleep(deadline - now)
                elif now - deadline > dt:  # continue from now: catching up would exceed the speed limits
                    deadline = now
                    self.overruns += 1
                wall = time.perf_counter()
                snapshot = tick % record_every == 0
                qpos = core.data.qpos.copy() if snapshot else None
                row = rows.observe(core) if snapshot and self.recording else None

                frame = self.server.latest()
                start = time.perf_counter()
                pressed = core.command(frame, start)
                sent = time.perf_counter()
                for text in core.supervisor.events:
                    self.event(text)
                core.supervisor.events.clear()

                if snapshot and self.camera:
                    if row is not None:
                        row = rows.complete(core, row, frame, time.perf_counter())
                        limited = [core.ik.at_limit(n, cfg.metrics.limit_eps).any() for n in ARMS]
                        self.live.add(row, limited, core.touching())
                        self.moved |= any(core.supervisor.held.values())
                        self.frames += 1
                    self.camera.snapshot(qpos, row, core.data.time)
                if snapshot and self.viewer:
                    self.viewer.update(core.data.qpos)
                    self.running = self.viewer.alive
                self._buttons(pressed)
                if self.camera:
                    self._camera_events()
                core.simulate()
                if tick % state_every == 0:
                    self.server.publish_state(self._state_message())
                self._log(frame, start, sent, wall)
                tick += 1
        except KeyboardInterrupt:
            pass
        finally:
            self._close(time.perf_counter() - begin)
        return self.run_dir

    def _close(self, wall_s: float) -> None:
        if self.recording:
            self.discard("the program stopped before it was saved")
        self.core.backend.stop()
        stats = {**self.server.stats, "page": self.server.page_summary()}
        for part in (self.server, self.camera, self.viewer):
            if part:
                part.stop()
        if self.camera:
            self._camera_events()  # an episode may have finished saving during shutdown
        self.telemetry.save(self.run_dir, {
            "cfg": self.cfg.raw, "server_stats": stats, "wall_s": wall_s, "sim_s": self.core.data.time,
            "overruns": self.overruns, "episodes": self.episodes,
        })  # fmt: skip


