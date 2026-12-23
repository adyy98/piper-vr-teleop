"""Messages sent by a pose source (headset page or replay client), and their conversion to the robot frame.

WebXR axes: x right, y up, z backwards. Robot axes: x forward, y left, z up.
"""

from dataclasses import dataclass, field

import numpy as np

AXES = np.array([[0, 0, -1.0], [-1.0, 0, 0], [0, 1.0, 0]])  # robot = AXES @ webxr
BUTTONS = {"arm", "pause", "record", "scene_reset", "recenter", "scale_up", "scale_down", "assist"}


class BadMessage(ValueError):
    pass


def quat_mul(a, b):
    w, v = a[0] * b[0] - a[1:] @ b[1:], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])
    return np.array([w, *v])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def rotvec(q):
    """Rotation vector of a wxyz quaternion, shortest way round."""
    q = -q if q[0] < 0 else q
    n = np.linalg.norm(q[1:])
    return 2 * q[1:] if n < 1e-9 else 2 * np.arctan2(n, q[0]) * q[1:] / n


def from_rotvec(r):
    a = np.linalg.norm(r)
    return np.array([1.0, *(np.asarray(r) / 2)]) if a < 1e-9 else np.array([np.cos(a / 2), *(np.sin(a / 2) * np.asarray(r) / a)])


def yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def rotate(q, v):
    t = 2 * np.cross(q[1:], v)
    return v + q[0] * t + np.cross(q[1:], t)


@dataclass
class Pose:
    pos: np.ndarray
    quat: np.ndarray  # wxyz


@dataclass
class Hand:
    tracked: bool = False
    pose: Pose | None = None
    grip: float = 0.0
    trigger: float = 0.0


@dataclass
class XRFrame:
    seq: int
    t_client: float
    t_recv: float
    hands: dict[str, Hand]
    head: Pose | None = None
    buttons: frozenset = field(default_factory=frozenset)


def _pose(raw) -> Pose:
    p, q = np.array(raw["p"], float), np.array(raw["q"], float)
    if p.shape != (3,) or q.shape != (4,) or not (np.isfinite(p).all() and np.isfinite(q).all()):
        raise BadMessage("pose must be 3 + 4 finite numbers")
    n = np.linalg.norm(q)
    if not 0.9 < n < 1.1:
        raise BadMessage("quaternion is not normalised")
    q /= n
    return Pose(AXES @ p, np.array([q[3], *(AXES @ q[:3])]))


def parse_frame(msg: dict, t_recv: float) -> XRFrame:
    """Raises BadMessage on anything malformed, so bad input never reaches the arms."""
    try:
        hands = {}
        for side in ("left", "right"):
            raw = msg["hands"].get(side)
            if not raw or not raw.get("tracked"):
                hands[side] = Hand()
                continue
            grip, trigger = float(raw["grip"]), float(raw["trigger"])
            if not (np.isfinite(grip) and np.isfinite(trigger)):
                raise BadMessage("grip and trigger must be finite")
            hands[side] = Hand(True, _pose(raw), float(np.clip(grip, 0, 1)), float(np.clip(trigger, 0, 1)))
        head = _pose(msg["head"]) if msg.get("head") else None
        t_client = float(msg["t"])
        if not np.isfinite(t_client):
            raise BadMessage("t must be finite")
        return XRFrame(int(msg["seq"]), t_client, t_recv, hands, head, frozenset(msg.get("buttons", ())) & BUTTONS)
    except BadMessage:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as e:
        raise BadMessage(f"malformed frame: {e!r}") from e


def to_webxr(pose: Pose) -> dict:
    """Inverse of the parsing step, used by the replay client."""
    p, v = AXES.T @ pose.pos, AXES.T @ pose.quat[1:]
    return {"p": p.tolist(), "q": [*v.tolist(), float(pose.quat[0])]}


def head_yaw(head: Pose) -> float:
    """Heading of the operator about the vertical axis; 0 means facing robot forward."""
    forward = rotate(head.quat, np.array([1.0, 0, 0]))
    if np.hypot(forward[0], forward[1]) < 0.3:  # looking almost straight down: use the top of the head
        forward = rotate(head.quat, np.array([0, 0, 1.0])) * (1 if forward[2] < 0 else -1)
    return float(np.arctan2(forward[1], forward[0]))
