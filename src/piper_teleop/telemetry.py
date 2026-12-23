"""Per-tick log of the control loop, written as one .npz per run."""

import json
from collections import deque
from pathlib import Path

import numpy as np

from .scene import ARMS

SCALARS = ("t", "wall", "ik_fail", "ik_ms", "loop_ms", "new_msg", "lat_net", "lat_queue", "lat_compute")
PER_ARM = {
    "engaged": 1, "raw": 7, "target": 7, "cmd": 7, "meas": 7, "qcmd": 6, "qmeas": 6, "sigma": 1,
    "limit": 6, "slip": 1, "unreach": 1, "grip_cmd": 1, "grip_meas": 1, "pull": 3, "blocked": 1,
}  # fmt: skip
BOOLS = {"ik_fail", "new_msg", "engaged", "limit", "slip", "unreach"}


class Telemetry:
    def __init__(self, cfg):
        self.columns, start = {}, 0
        widths = [(k, 1) for k in SCALARS] + [(f"{a}_{k}", w) for a in ARMS for k, w in PER_ARM.items()]
        for name, width in widths:
            self.columns[name] = slice(start, start + width)
            start += width
        self.width = start
        self.rows = deque(maxlen=int(cfg.metrics.max_minutes * 60 * cfg.timing.control_hz))
        self.states = deque(maxlen=self.rows.maxlen)
        self.events: list[dict] = []

    def add(self, state: str, values: dict) -> None:
        row = np.full(self.width, np.nan)
        for name, value in values.items():
            row[self.columns[name]] = value
        self.rows.append(row)
        self.states.append(state)

    def save(self, run_dir: Path, meta: dict) -> None:
        table = np.array(self.rows).reshape(-1, self.width)
        out = {"state": np.array(self.states, dtype=str)}
        for name, cols in self.columns.items():
            column = table[:, cols] if cols.stop - cols.start > 1 else table[:, cols.start]
            out[name] = column.astype(bool) if name.split("_", 1)[-1] in BOOLS or name in BOOLS else column
        np.savez_compressed(run_dir / "telemetry.npz", **out)
        (run_dir / "events.json").write_text(json.dumps(self.events, indent=1))
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
