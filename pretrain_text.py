"""Language pretraining on WikiText-103 bytes, resumable in rounds (free CPU runners run <= 6 h per job).

The frozen machine (mem orders 1,4,8,12 + copy read-out + clock + seasonal + anticipation) or a same-size reference
transformer reads Wikipedia one byte at a time and learns to predict the next byte. The learning-rate schedule runs on
cumulative training time over all rounds, so both architectures get the same compute.
Each round: resume state -> train --minutes -> evaluate on held-out validation -> write samples -> save state.
If more rounds remain, write chain_next.json (the command for the next round) for the workflow to dispatch."""
import argparse, json, math, os, shlex, sys, time
import numpy as np
import torch
import torch.nn as nn
from pfm.one import OneMachine
from pfm.realworld import STREAMS_REAL, SID
from talk import GPT

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--arch", default="machine", choices=["machine", "gpt"])
ap.add_argument("--R", type=int, default=512); ap.add_argument("--L", type=int, default=6); ap.add_argument("--RM", type=int, default=1024)
ap.add_argument("--d", type=int, default=256, help="gpt width"); ap.add_argument("--gL", type=int, default=5, help="gpt layers")
ap.add_argument("--B", type=int, default=16); ap.add_argument("--T", type=int, default=512)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--minutes", type=float, default=290, help="training time in this round")
ap.add_argument("--rounds", type=int, default=8, help="total rounds; the schedule spans rounds*minutes of training")
ap.add_argument("--eval_every", type=float, default=30, help="minutes")
ap.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", os.cpu_count() or 4)))
ap.add_argument("--resume_from_run", default="", help="(workflow) run id whose checkpoint artifact was restored")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.set_num_threads(a.threads)
from pfm import continuous
continuous.CTConv.CHECKPOINT = False

OUT = os.path.join("runs", "pretrain", a.tag)
CK = os.path.join("ckpt_upload", a.tag, "state.pt")
os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.dirname(CK), exist_ok=True)
if not os.path.exists("data/wt103/val.bin"):
    import subprocess
    subprocess.run([sys.executable, "data/build_wikitext.py"], check=True)
tr = np.memmap("data/wt103/train.bin", dtype=np.uint8, mode="r")
va = np.fromfile("data/wt103/val.bin", dtype=np.uint8)
TXT = SID["text"]

if a.arch == "machine":
    m = OneMachine(STREAMS_REAL, R=a.R, L=a.L, M=8, RM=a.RM, seed=a.seed, mem_orders=(1, 4, 8, 12), copy_out=True,
                   clock=True, seasonal=True, anticipate=True)
else:
    m = GPT(d=a.d, L=a.gL, H=max(1, a.d // 64), T=a.T)
opt = torch.optim.AdamW(m.parameters(), lr=a.lr if a.arch == "machine" else 1e-3)
base_lr = opt.param_groups[0]["lr"]
NP = sum(p.numel() for p in m.parameters())
budget = a.rounds * a.minutes * 60
state = dict(step=0, train_sec=0.0, bytes=0, round=0, curve=[], rng=None)
for p in (CK, os.path.join("ckpt_restore", a.tag, "state.pt")):
    if os.path.exists(p):
        ck = torch.load(p, weights_only=False)
        m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
        print("resumed", p, {k: v for k, v in state.items() if k not in ("curve", "rng")}, flush=True)
        break
rng = np.random.default_rng(a.seed + 1000 * state["round"])
state["round"] += 1


def batch(src, idx, T):
    X = torch.tensor(np.stack([np.asarray(src[i:i + T + 1]) for i in idx]).astype(np.float64))
    return X[:, :-1], X[:, 1:]


def loss_of(x, y, train=True):
    if a.arch == "gpt":
        lg = m(x.long())
        return nn.functional.cross_entropy(lg.reshape(-1, 256), y.reshape(-1).long(), reduction="none").view(y.shape), 0.0
    s = torch.full(x.shape, TXT, dtype=torch.long)
    one = torch.ones(x.shape); nan = torch.full(x.shape, float("nan"), dtype=torch.float64)
    h, ha = m.forward_all(x, s, one, one, t_in=nan, t_out=nan)
    extra = 0.0
    if train:
        w_, c_ = m.anticipation_nll(ha, s, one)
        extra = (w_ + c_).mean()
    return m.nll(h, s, y), extra


VAL_IDX = np.random.default_rng(12345).integers(0, len(va) - a.T - 1, 64)


@torch.no_grad()
def val_bpb():
    m.eval()
    tot, n = 0.0, 0
    for i in range(0, len(VAL_IDX), 16):
        x, y = batch(va, VAL_IDX[i:i + 16], a.T)
        l, _ = loss_of(x, y, train=False)
        tot += float(l[:, 8:].sum()); n += l[:, 8:].numel()
    m.train()
    return tot / n / math.log(2)


@torch.no_grad()
def sample(prompt, n=400, temp=0.8, seed=0):
    m.eval()
    g = torch.Generator().manual_seed(seed)
    out = list(prompt.encode())
    if a.arch == "gpt":
        for _ in range(n):
            p = torch.softmax(m(torch.tensor(out[-a.T:])[None])[0, -1] / temp, -1)
            out.append(int(torch.multinomial(p, 1, generator=g)))
    else:
        st = m.init_state(1); s = torch.tensor([TXT]); one = torch.ones(1)
        h = None
        for b in out:
            h, st = m.step(torch.tensor([float(b)], dtype=torch.float64), s, one, one, st)
        for _ in range(n):
            lp = m.symbol_logp(h, TXT)[0]
            cur = int(torch.multinomial(torch.softmax(lp / temp, -1), 1, generator=g)); out.append(cur)
            h, st = m.step(torch.tensor([float(cur)], dtype=torch.float64), s, one, one, st)
    m.train()
    return bytes(out).decode("utf-8", errors="replace")


print(f"{a.tag}: {a.arch} params {NP}, round {state['round']}/{a.rounds}, threads {a.threads}", flush=True)
t_round, last_eval = time.time(), time.time()
while time.time() - t_round < a.minutes * 60 and state["train_sec"] < budget:
    t1 = time.time()
    frac = min(1.0, state["train_sec"] / budget)
    for g_ in opt.param_groups:
        g_["lr"] = base_lr * min(1, (state["step"] + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
    x, y = batch(tr, rng.integers(0, len(tr) - a.T - 1, a.B), a.T)
    l, extra = loss_of(x, y)
    loss = l[:, 8:].mean() + extra
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    state["step"] += 1; state["bytes"] += a.B * a.T; state["train_sec"] += time.time() - t1
    if state["step"] % 50 == 0:
        print(dict(step=state["step"], train_bpb=round(float(l[:, 8:].mean().detach()) / math.log(2), 3), hours=round(state["train_sec"] / 3600, 2),
                   Mbytes=round(state["bytes"] / 1e6, 1)), flush=True)
    if time.time() - last_eval > a.eval_every * 60:
        last_eval = time.time()
        state["curve"].append(dict(step=state["step"], hours=state["train_sec"] / 3600, bytes=state["bytes"], val_bpb=val_bpb()))
        print("VAL", state["curve"][-1], flush=True)

state["curve"].append(dict(step=state["step"], hours=state["train_sec"] / 3600, bytes=state["bytes"], val_bpb=val_bpb()))
print("VAL", state["curve"][-1], flush=True)
torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), state=state, args=vars(a)), CK)
done = state["train_sec"] >= budget - 60 or state["round"] >= a.rounds
prompts = ["The history of the city began in", "In 1914 , the war", " = Music = \n The band released their first album"]
smp = {p: sample(p) for p in prompts}
json.dump(dict(args=vars(a), params=NP, round=state["round"], done=done, words_seen=state["bytes"] / 5.6, curve=state["curve"], samples=smp),
          open(os.path.join(OUT, "progress.json"), "w"), indent=1)
with open(os.path.join(OUT, "samples.txt"), "a") as f:
    f.write(f"\n##### round {state['round']}  hours {state['train_sec'] / 3600:.2f}  bytes {state['bytes']}  val_bpb {state['curve'][-1]['val_bpb']:.3f}\n")
    for p, s_ in smp.items():
        f.write("-" * 40 + "\n" + s_ + "\n")
if done:
    torch.save(m.state_dict(), os.path.join(OUT, "model.pt"))
elif os.environ.get("GITHUB_RUN_ID"):
    argv = [x for i, x in enumerate(sys.argv[1:]) if not (x == "--resume_from_run" or (i > 0 and sys.argv[i] == "--resume_from_run"))]
    cmd = "python3 pretrain_text.py " + " ".join(shlex.quote(x) for x in argv) + f" --resume_from_run {os.environ['GITHUB_RUN_ID']}"
    json.dump([cmd], open("chain_next.json", "w"))
for p_, s_ in smp.items():
    print("=" * 60); print(s_)
