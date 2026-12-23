"""What the operator is asked to do: the objects, where they can be held, and when the task is done.

Poses are {body name: (position, quaternion wxyz)} in the robot frame.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .protocol import rotate

CUBES = {"red_cube": ([0.34, -0.22], [0.85, 0.15, 0.12, 1]), "blue_cube": ([0.34, 0.22], [0.12, 0.35, 0.85, 1])}
CUBE_HALF = 0.02
BIN_XY = (0.34, 0.0)  # further out, the wrist cannot point straight down above the bin
BIN_HALF, BIN_HEIGHT = 0.08, 0.05
TRAY_XY, PLATFORM_XY = (0.25, 0.0), (0.38, 0.0)
TRAY_HALF = (0.04, 0.17, 0.005)
HANDLE_Y, HANDLE_HALF = 0.15, (0.012, 0.012, 0.035)
BLOCK_HALF = 0.015
PLATFORM_HALF = (0.06, 0.10, 0.02)


@dataclass(frozen=True)
class Grasp:
    body: str
    point: tuple  # in the body frame [m]
    half: float  # half the thickness between the fingers [m]


@dataclass(frozen=True)
class Task:
    text: str
    objects: tuple  # free bodies
    fixed: tuple
    grasps: dict[str, Grasp]
    success: Callable[[dict], bool]


def _cubes_done(poses: dict) -> bool:
    centre = np.asarray(poses["bin"][0])
    gaps = [np.asarray(poses[n][0]) - centre for n in CUBES]
    return all(np.abs(g[:2]).max() < BIN_HALF and g[2] < BIN_HEIGHT + 0.01 for g in gaps)


def _tray_done(poses: dict) -> bool:
    (tray, turn), block = poses["tray"], np.asarray(poses["block"][0])
    away = np.asarray(tray) - np.asarray(poses["platform"][0])
    level = rotate(np.asarray(turn, float), np.array([0, 0, 1.0]))[2] > np.cos(np.radians(8))
    seated = np.abs(away[:2]).max() < 0.05 and abs(away[2] - 2 * PLATFORM_HALF[2]) < 0.012
    on_tray = np.abs(block[:2] - np.asarray(tray)[:2]) < np.array(TRAY_HALF[:2]) + 0.005
    return bool(level and seated and on_tray.all() and block[2] > tray[2])


TASKS = {
    "cubes": Task(
        "Pick up the cubes and place them in the bin.", tuple(CUBES), ("bin",),
        {n: Grasp(n, (0, 0, 0), CUBE_HALF) for n in CUBES}, _cubes_done,
    ),
    "tray": Task(
        "Lift the tray with both hands and place it on the platform without dropping the block.",
        ("tray", "block"), ("platform",),
        {f"{side}_handle": Grasp("tray", (0, y, 0.052), HANDLE_HALF[1])
         for side, y in (("left", HANDLE_Y), ("right", -HANDLE_Y))}, _tray_done,
    ),
}  # fmt: skip
