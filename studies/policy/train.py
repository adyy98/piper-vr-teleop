"""Trains one arm: train.py ARM SEED --cache DIR --out DIR --steps N. Resumes by itself from last.pt; stops at --hours."""

import argparse
import json
import math
import queue
import random
import threading
import time
from pathlib import Path

import numpy as np
import torch
from arms import ARMS, CHUNK
from model import batch, build

p = argparse.ArgumentParser()
p.add_argument("arm")
p.add_argument("seed", type=int)
p.add_argument("--cache", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--steps", type=int, default=30000)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=4e-5)
p.add_argument("--hours", type=float, default=3.0)
p.add_argument("--save-every", type=int, default=5000)
p.add_argument("--scratch-net", action="store_true")
p.add_argument("--episodes", type=int, nargs="+", help="overfit test: only these episodes of the arm")
p.add_argument("--log-every", type=int, default=200)
a = p.parse_args()
torch.manual_seed(a.seed)
random.seed(a.seed)
np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cpu":
    torch.set_num_threads(2)
torch.backends.cudnn.benchmark = True
out = a.out / f"{a.arm}_s{a.seed}"
out.mkdir(parents=True, exist_ok=True)

parts, picks, states, actions = [], [], [], []
for name, lo, hi in ARMS[a.arm]:
    z, img = np.load(a.cache / f"{name}.npz"), np.load(a.cache / f"{name}.npy", mmap_mode="r")
    assert z["episode"].max() + 1 >= hi, f"{name} has too few episodes"
    ends = np.append(np.flatnonzero(np.diff(z["episode"])) + 1, len(z["episode"]))
    use = [
        i
        for i, f in enumerate(z["keep"])
        if lo <= z["episode"][f] < hi and (a.episodes is None or z["episode"][f] in a.episodes)
    ]
    picks += [(len(parts), i, int(z["keep"][i]), int(ends[z["episode"][z["keep"][i]]])) for i in use]
    parts.append((img, z["state"], z["action"]))
    m = np.isin(z["episode"], np.arange(lo, hi) if a.episodes is None else a.episodes)
    states.append(z["state"][m])
    actions.append(z["action"][m])
S, A = np.concatenate(states), np.concatenate(actions)
floor = np.tile(np.r_[np.full(6, 0.02), 0.005], 2).astype(
    np.float32
)  # joints that hardly move must not blow up
stats = {
    k: torch.from_numpy(v.astype(np.float32))
    for k, v in dict(
        state_mean=S.mean(0),
        state_std=np.maximum(S.std(0), floor),
        action_mean=A.mean(0),
        action_std=np.maximum(A.std(0), floor),
    ).items()
}
picks = np.array(picks)
print(a.arm, "samples", len(picks), "frames", len(S), "device", dev, flush=True)

net = build(dev, pretrained=not a.scratch_net)
opt = torch.optim.AdamW(net.get_optim_params(), lr=a.lr, weight_decay=1e-4, fused=dev == "cuda")
for g in opt.param_groups:
    g["lr"] = a.lr
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda i: min((i + 1) / 500, 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(i / a.steps, 1))))
)
step, last = 0, out / "last.pt"
if last.exists():
    c = torch.load(last, map_location=dev, weights_only=True)
    net.load_state_dict(c["model"])
    opt.load_state_dict(c["opt"])
    sched.load_state_dict(c["sched"])
    step = c["step"]
    print("resumed at", step, flush=True)


def feed(q, rng):
    while True:
        rows = picks[rng.integers(0, len(picks), a.batch)]
        im = np.stack([parts[k][0][i] for k, i, *_ in rows])
        st = np.stack([parts[k][1][f] for k, _, f, _ in rows])
        idx = [np.minimum(np.arange(f, f + CHUNK), e - 1) for _, _, f, e in rows]
        ac = np.stack([parts[r[0]][2][j] for r, j in zip(rows, idx)])
        pad = np.stack([np.arange(f, f + CHUNK) >= e for *_, f, e in rows])
        t = [torch.from_numpy(x) for x in (im, st, ac, pad)]
        q.put([x.pin_memory() for x in t] if dev == "cuda" else t)


q = queue.Queue(8)
for w in range(2 if dev == "cuda" else 1):
    threading.Thread(target=feed, args=(q, np.random.default_rng([a.seed, step, w])), daemon=True).start()


def export(name):
    torch.save(
        {
            "model": {
                k: v.half() if v.is_floating_point() else v
                for k, v in net.state_dict().items()
                if "vae_encoder" not in k
            },
            "stats": stats,
            "arm": a.arm,
            "seed": a.seed,
            "step": step,
        },
        out / name,
    )


log, t0, run, n = open(out / "log.jsonl", "a"), time.time(), {}, 0
net.train()
while step < a.steps:
    im, st, ac, pad = q.get()
    b = batch(im, st, stats, dev)
    b["action"] = (ac.to(dev) - stats["action_mean"].to(dev)) / stats["action_std"].to(dev)
    b["action_is_pad"] = pad.to(dev)
    with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
        loss, info = net(b)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    opt.step()
    sched.step()
    step += 1
    n += 1
    if not math.isfinite(info["l1_loss"]):
        raise SystemExit("loss is not finite")
    for k, v in info.items():
        run[k] = run.get(k, 0) + v
    if step % a.log_every == 0 or step == a.steps:
        r = {
            "step": step,
            **{k: round(v / n, 5) for k, v in run.items()},
            "s": round(time.time() - t0, 1),
            "gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else 0,
        }
        print(a.arm, a.seed, r, flush=True)
        log.write(json.dumps(r) + "\n")
        log.flush()
        run, n = {}, 0
    over = time.time() - t0 > a.hours * 3600
    if step % a.save_every == 0 or over:
        torch.save(
            {"model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step},
            out / "last.tmp",
        )
        (out / "last.tmp").rename(last)
    if over:
        raise SystemExit("time cap reached; run again to resume")
export("final.pt")
last.unlink(missing_ok=True)
(out / "DONE").write_text(str(step))
print("DONE", a.arm, a.seed, flush=True)
