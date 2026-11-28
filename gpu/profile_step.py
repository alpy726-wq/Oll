"""Where does a training step of the frozen OneMachine spend its time? Times forward+backward of one batch per domain
with torch.profiler and prints the top ops. Usage: python gpu/profile_step.py --R 96 --RM 1024 --T 128 --B 16"""
import argparse, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from pfm.one import OneMachine
from pfm.realworld import STREAMS_REAL, RealData, make_batch, DOMAINS

ap = argparse.ArgumentParser()
ap.add_argument("--R", type=int, default=96); ap.add_argument("--L", type=int, default=3)
ap.add_argument("--RM", type=int, default=1024); ap.add_argument("--T", type=int, default=128)
ap.add_argument("--B", type=int, default=16); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--device", default="cpu"); ap.add_argument("--mem_orders", default="1,4,8,12")
ap.add_argument("--reps", type=int, default=2); ap.add_argument("--no_ckpt", action="store_true"); ap.add_argument("--top", type=int, default=25)
a = ap.parse_args()
from pfm import continuous
continuous.CTConv.CHECKPOINT = not a.no_ckpt
torch.set_num_threads(a.threads); torch.manual_seed(0); rng = np.random.default_rng(0)
m = OneMachine(STREAMS_REAL, R=a.R, L=a.L, M=8, RM=a.RM, mem_orders=tuple(int(v) for v in a.mem_orders.split(",")),
               clock=True, anticipate=True, seasonal=True, copy_out=True).to(a.device)
train = RealData("train")
batches = [make_batch(train, rng, a.B, a.T, [d], a.device) for d in DOMAINS]


def step(b):
    h, ha = m.forward_all(b["x"], b["s"], b["dt"], b["q"], t_in=b["t_in"], t_out=b["t_out"])
    w_, c_ = m.anticipation_nll(ha, b.get("s_next", b["s_out"]), b.get("q_next", b["q"]))
    l = m.nll(h, b["s_out"], b["y"]) + w_ + c_
    loss = (l * b["mask"]).sum() / b["mask"].sum()
    m.zero_grad(); loss.backward()


for b in batches:
    step(b)  # warm-up
per = {}
for b in batches:
    t = time.time()
    for _ in range(a.reps):
        step(b)
    per[b["domains"][0]] = (time.time() - t) / a.reps
nb = sum(int(b["mask"].sum()) for b in batches) / len(batches)
print("sec/step per domain", {k: round(v, 3) for k, v in per.items()}, "| events/s", round(nb / (sum(per.values()) / len(per))))
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
    for b in batches:
        step(b)
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=a.top))
