"""Scaling ladder: compares runs of several sizes trained on the same data stream. For each run: parameters,
bytes read, held-out bits/byte per source; and, at equal accelerator time, which size reached the lowest loss.
python -m oll_jax.ladder /kaggle/working/ladder/*"""
import json, os, sys
import numpy as np

runs = []
for d in sys.argv[1:]:
    f = os.path.join(d, "progress.json")
    if os.path.exists(f):
        p = json.load(open(f)); c = p["meta"]["curve"]
        runs.append(dict(dir=d, size=p["size"], params=p["params"], curve=[(x["hours"], x["bytes"], float(np.mean(list(x["val_bpb"].values()))), x["val_bpb"]) for x in c]))
if not runs:
    sys.exit("no progress.json found")
print(f"{'size':5s} {'params':>8s} {'GB read':>8s} {'hours':>6s} {'mean val bpb':>12s}  per source")
for r in runs:
    h, b, m, per = r["curve"][-1]
    print(f"{r['size']:5s} {r['params'] / 1e6:7.1f}M {b / 1e9:8.3f} {h:6.2f} {m:12.3f}  " + " ".join(f"{k}={v:.2f}" for k, v in per.items()))
t = min(r["curve"][-1][0] for r in runs)
at = {r["size"]: float(np.interp(t, [c[0] for c in r["curve"]], [c[2] for c in r["curve"]])) for r in runs}
best = min(at, key=at.get)
print(f"\nat equal time ({t:.2f} h): " + ", ".join(f"{k} {v:.3f}" for k, v in at.items()) + f"  -> lowest: {best}")
