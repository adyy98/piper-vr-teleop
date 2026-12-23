"""Decodes the small datasets once into flat arrays: prepare.py DATA_DIR CACHE_DIR [names...]"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from arms import ARMS, CAMERAS, EVERY, H, W

MOST = max(last for arm in ARMS.values() for _, _, last in arm)
src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for name in sys.argv[3:] or ("demos",):
    root = src / name
    if not root.exists() or (out / f"{name}.npz").exists():
        continue
    t = [
        pq.read_table(f, columns=["action", "observation.state", "episode_index", "frame_index"])
        for f in sorted((root / "data").rglob("*.parquet"))
    ]
    col = lambda k: np.concatenate([np.array(x[k].to_pylist()) for x in t])
    ep, frame = col("episode_index").ravel(), col("frame_index").ravel()
    assert (np.diff(ep) >= 0).all()
    n = int((ep < MOST).sum())
    ep, frame = ep[:n], frame[:n]  # later episodes are not used by any arm
    keep = np.flatnonzero(frame % EVERY == 0)
    slot = np.full(len(ep), -1)
    slot[keep] = np.arange(len(keep))
    images = np.lib.format.open_memmap(
        out / f"{name}.tmp.npy", "w+", np.uint8, (len(keep), len(CAMERAS), H, W, 3)
    )

    def decode(j):
        i = 0
        for f in sorted((root / "videos" / f"observation.images.{CAMERAS[j]}").rglob("*.mp4")):
            with av.open(str(f)) as box:
                box.streams.video[0].thread_count = 1
                for img in box.decode(video=0):
                    if i >= len(ep):
                        break
                    if slot[i] >= 0:
                        images[slot[i], j] = img.to_ndarray(format="rgb24")
                    i += 1
        assert i == len(ep), (name, CAMERAS[j], i, len(ep))

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(decode, range(len(CAMERAS))))
    images.flush()
    (out / f"{name}.tmp.npy").rename(out / f"{name}.npy")
    np.savez(
        out / f"{name}.npz",
        action=col("action").astype(np.float32)[:n],
        state=col("observation.state").astype(np.float32)[:n],
        episode=ep,
        keep=keep,
    )
    print(name, "episodes", ep.max() + 1, "frames", len(ep), "images", images.shape, flush=True)
