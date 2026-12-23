"""Success per arm and test set with intervals, and the paired comparison that was fixed in advance. summary.py EVAL_DIR"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

runs = {
    f.stem: {(r["set"], r["i"]): r for r in map(json.loads, f.read_text().splitlines())}
    for f in sorted(Path(sys.argv[1]).glob("*.jsonl"))
}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / 2 / n) / d, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return f"{k:3d}/{n:<3d} {100 * p:5.1f} % [{100 * (m - h):.0f}, {100 * (m + h):.0f}]"


for name, r in runs.items():
    for s in ("near", "wide", "far", "dev"):
        x = [v for (t, _), v in r.items() if t == s]
        if x:
            sp = [q for v in x for q in v["sparc"] if q is not None]
            jerk = [v["jerk_rms"] for v in x if v["jerk_rms"] is not None]
            print(
                f"{name:18s} {s:5s} both {wilson(sum(v['success'] for v in x), len(x))}  cubes {wilson(sum(v['cubes'] for v in x), 2 * len(x))}  lifted {np.mean([sum(v['lifted'].values()) / 2 for v in x]):.2f}  SPARC {np.median(sp) if sp else float('nan'):.2f}  jerk {np.median(jerk) if jerk else float('nan'):.0f}  touch {np.mean([v['arms_touch_s'] + v['table_touch_s'] for v in x]):.2f} s  faults {sum(v['failure'] is not None for v in x)}"
            )
arms = defaultdict(list)
for n in runs:
    if "_s" in n and "_x" not in n:
        arms[n.rsplit("_s", 1)[0]].append(n)
rng = np.random.default_rng(0)
print("\npaired differences on near + wide, mean over seeds; interval: bootstrap over the starts")
for a, b in (("A6", "B50"), ("A6", "C200"), ("B50", "C200"), ("D50_plain", "B50"), ("E50_unfiltered", "B50")):
    if a not in arms or b not in arms:
        continue
    keys = sorted(
        k for k in set.intersection(*(set(runs[n]) for n in arms[a] + arms[b])) if k[0] in ("near", "wide")
    )
    if not keys:
        continue
    for what, f in (
        ("both cubes", lambda r: float(r["success"])),
        ("cubes placed", lambda r: r["cubes"] / 2),
    ):
        m = lambda names: np.array([[f(runs[n][k]) for k in keys] for n in names])
        x, y = m(arms[a]), m(arms[b])
        d = y.mean(0) - x.mean(0)
        boot = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        seeds = [round(100 * (q - p), 1) for p, q in zip(x.mean(1), y.mean(1))]
        verdict = (
            "helps"
            if d.mean() >= 0.10 and lo > 0 and min(seeds) > 0 and len(seeds) > 1
            else "hurts"
            if hi < 0 and max(seeds) < 0 and len(seeds) > 1
            else "not shown"
        )
        if max(x.mean(), y.mean()) < 0.05:
            verdict = "inconclusive, both near zero"
        print(
            f"{b} - {a}  {what:12s} {100 * d.mean():+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]  per seed {seeds}  -> {verdict}"
        )
