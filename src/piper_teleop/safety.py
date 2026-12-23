"""Operator state machine. It decides which arms may move; it never computes motion."""

from enum import Enum

import numpy as np

from .protocol import XRFrame, head_yaw, quat_conj, quat_mul, rotvec


class State(str, Enum):
    IDLE = "idle"  # started, waiting for the operator
    READY = "ready"  # each arm follows while its grip is held
    PAUSED = "paused"
    RESETTING = "resetting"
    FAULT = "fault"


class Supervisor:
    def __init__(self, cfg):
        self.cfg, self.map = cfg.safety, cfg.mapping
        self.state, self.reason = State.IDLE, "press A to start"
        self.yaw, self.scale = 0.0, cfg.mapping.scale
        self.held = {"left": False, "right": False}  # clutch closed
        self.need_release = {"left": True, "right": True}
        self.lost_since = {"left": None, "right": None}
        self.last_hand = {"left": None, "right": None}
        self.last_seq, self.last_buttons, self.pause_since = -1, frozenset(), None
        self.bad_time = 0.0
        self.scene = self.resume = False  # this reset also puts the objects back; it ends in READY
        self.events: list[str] = []

    def _go(self, state: State, reason: str) -> None:
        if state != self.state:
            self.events.append(f"{state.value}: {reason}")
        self.state, self.reason = state, reason
        if state != State.RESETTING:
            self.scene = self.resume = False
        if state != State.READY:
            self._drop("left"), self._drop("right")

    def _drop(self, side: str) -> None:
        self.held[side] = False
        self.need_release[side] = True

    def update(self, frame: XRFrame | None, now: float) -> frozenset:
        """Returns the buttons newly pressed in this step."""
        if frame is None or now - frame.t_recv > self.cfg.stale_fault_s:
            if self.state in (State.READY, State.RESETTING):
                self._go(State.FAULT, "controller data stopped; press A to continue")
            self.last_hand = {"left": None, "right": None}
            self.pause_since = None
            return frozenset()
        if frame.seq == self.last_seq:
            return frozenset()
        self.last_seq = frame.seq
        pressed = frame.buttons - self.last_buttons
        self.last_buttons = frame.buttons
        self._clutches(frame, now)

        if "pause" in pressed:
            self.pause_since = now
            self._go(State.PAUSED, "paused; press A to continue, hold B to go home")
        elif "pause" not in frame.buttons:
            self.pause_since = None
        elif self.pause_since is not None and now - self.pause_since > self.cfg.hold_reset_s:
            self.pause_since = None
            self._go(State.RESETTING, "moving home")
        if "scene_reset" in pressed and "pause" not in frame.buttons and not self.scene:
            if self.state != State.RESETTING:
                self.resume = self.state == State.READY
            self.scene = True
            self._go(State.RESETTING, "moving home, then the objects are put back; B stops")
        if "arm" in pressed and "pause" not in frame.buttons and self.state in (State.IDLE, State.PAUSED, State.FAULT):
            if frame.head is None:
                self.events.append("head pose missing; put the headset on, then press A")
            else:
                self._recenter(frame)
                self._go(State.READY, "hold a grip to move that arm")
        if "recenter" in pressed and not any(self.held.values()):
            self._recenter(frame)
        if not any(self.held.values()):
            step = ("scale_up" in pressed) - ("scale_down" in pressed)
            self.scale = float(np.clip(self.scale + 0.25 * step, self.map.scale_min, self.map.scale_max))
        return pressed

    def _recenter(self, frame: XRFrame) -> None:
        if frame.head is not None:
            self.yaw = head_yaw(frame.head)

    def _clutches(self, frame: XRFrame, now: float) -> None:
        for side, hand in frame.hands.items():
            if not hand.tracked:
                self.lost_since[side] = self.lost_since[side] or now
                if self.held[side] and now - self.lost_since[side] > self.cfg.tracking_grace_s:
                    self._drop(side)
                    self.events.append(f"{side}: tracking lost, arm released")
                continue
            self.lost_since[side] = None
            last = self.last_hand[side]
            self.last_hand[side] = (hand.pose, frame.t_client)
            if last and self.held[side]:
                dt = max(frame.t_client - last[1], 1e-3)
                move = np.linalg.norm(hand.pose.pos - last[0].pos)
                turn = np.linalg.norm(rotvec(quat_mul(hand.pose.quat, quat_conj(last[0].quat))))
                c = self.cfg
                if move > min(c.max_hand_speed * dt, c.max_gap_move) or turn > min(c.max_hand_turn * dt, c.max_gap_turn):
                    self._drop(side)
                    self.events.append(f"{side}: tracking jump, arm released")
                    continue
            if hand.grip < self.map.grip_off:
                self.held[side] = False
                self.need_release[side] = False
            elif hand.grip > self.map.grip_on and self.state == State.READY and not self.need_release[side]:
                self.held[side] = True

    def check_arms(self, following_error: float, ik_ok: bool, dt: float) -> bool:
        """Fault when the arms do not do what they are told for a sustained time. True in the tick it happens."""
        bad = following_error > self.cfg.following_fault or not ik_ok
        self.bad_time = self.bad_time + dt if bad else 0.0
        if self.bad_time > self.cfg.fault_delay_s and self.state in (State.READY, State.RESETTING):
            why = "arm is not following its command" if ik_ok else "no safe joint motion found"
            self._go(State.FAULT, f"{why}; move the hands back, then press A")
            return True
        return False

    def fail(self, reason: str) -> None:
        """The arms stopped by themselves."""
        if self.state != State.FAULT or self.reason != reason:
            self._go(State.FAULT, reason)

    def reset_done(self, ok: bool) -> None:
        if ok and self.resume:
            self._go(State.READY, "objects are back; open the grips, then hold one to move that arm")
            self._drop("left"), self._drop("right")
        elif ok:
            self._go(State.IDLE, "home; press A to start")
        else:
            self._go(State.FAULT, "could not reach home; move the arms clear, then press A")
