"""Training throughput of the one model (Oll) and of a same-size transformer on one GPU: forward+backward events per
second and peak memory, text batches and an irregular-clock sensor batch, at several sizes.
Run on Modal: gpu.yml job  run:H100:gpu/bench_oll.py   (writes /vol/results/bench_oll.json)."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from pfm.oll import Oll
from pfm.realworld import STREAMS_REAL, SID, RealData, make_batch
from talk import GPT

dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
Oll.CHECKPOINT = True
d = RealData("train")
out = dict(gpu=torch.cuda.get_device_name(), runs=[])
SIZES = [(128, 4, 96, 2), (512, 6, 256, 6), (1024, 8, 512, 8), (2048, 8, 768, 12)]   # (R, L) of Oll ~ (d, layers) of GPT


def timeit(f, reps=5):
    f(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t = time.time()
    for _ in range(reps):
        f()
    torch.cuda.synchronize()
    return (time.time() - t) / reps, torch.cuda.max_memory_allocated() / 1e9


for R, L, dg, Lg in SIZES:
    for B, T in ((16, 512), (32, 512)):
        try:
            m = Oll(STREAMS_REAL, R=R, L=L, M=8, RM=1024).to(dev)
            np_ = sum(p.numel() for p in m.parameters())
            for dom in ("text", "weather"):
                b = make_batch(d, np.random.default_rng(0), B, T, [dom], dev)

                def step():
                    h, ha, _ = m.forward_seq(b["x"], b["s"], b["dt"], b["q"], b["t_in"], b["t_out"], None, None, False)
                    w, c = m.anticipation_nll(ha, b["s_out"], b["q"])
                    l = m.nll(h, b["s_out"], b["y"]) + w + c
                    m.zero_grad(set_to_none=True); ((l * b["mask"]).sum() / b["mask"].sum()).backward()
                sec, mem = timeit(step)
                out["runs"].append(dict(model="Oll", R=R, L=L, params=np_, B=B, T=T, domain=dom, sec_per_step=sec, events_per_sec=B * T / sec, peak_gb=mem))
                print(out["runs"][-1], flush=True)
            del m; torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as e:
            out["runs"].append(dict(model="Oll", R=R, L=L, B=B, T=T, error="out of memory")); print("OOM", R, L, B, T, flush=True)
            torch.cuda.empty_cache()
        g = GPT(d=dg, L=Lg, H=max(1, dg // 64), T=T).to(dev)
        npg = sum(p.numel() for p in g.parameters())
        x = torch.randint(0, 256, (B, T + 1), device=dev)

        def gstep():
            lg = g(x[:, :-1])
            loss = torch.nn.functional.cross_entropy(lg.reshape(-1, 256), x[:, 1:].reshape(-1))
            g.zero_grad(set_to_none=True); loss.backward()
        sec, mem = timeit(gstep)
        out["runs"].append(dict(model="GPT", d=dg, layers=Lg, params=npg, B=B, T=T, domain="text", sec_per_step=sec, events_per_sec=B * T / sec, peak_gb=mem))
        print(out["runs"][-1], flush=True)
        del g; torch.cuda.empty_cache()
os.makedirs("/vol/results", exist_ok=True)
json.dump(out, open("/vol/results/bench_oll.json", "w"), indent=1)
print(json.dumps(out)[:3000])
