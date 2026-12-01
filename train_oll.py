"""Train the one model (pfm.oll.Oll) on real data: the frozen v4 corpus (weather, electricity, markets, speech, books),
WikiText-103 (Wikipedia), and, when present, the large corpus (Monash series + FineWeb-edu, gpu/bigdata.py).

Same script on CPU runners (resumable rounds, see .github/workflows/pretrain.yml) and on GPUs (Modal).
--carry f: a fraction f of the text rows read long stretches with the state carried from segment to segment
(the model learns to use what it read pages ago); the other rows are random windows from a fresh state.
Writes OUT/progress.json (curve: bytes of text read vs held-out WikiText bits/byte, per-domain v4 val) and, at the end,
OUT/model.pt (config + weights)."""
import argparse, json, math, os, shlex, sys, time
import numpy as np
import torch

from pfm.oll import Oll
from pfm.realworld import STREAMS_REAL, SID, RealData, make_batch, fixed_eval_set

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--R", type=int, default=128); ap.add_argument("--L", type=int, default=4); ap.add_argument("--M", type=int, default=8)
ap.add_argument("--RM", type=int, default=1024); ap.add_argument("--heads", type=int, default=1)
ap.add_argument("--halflife", default="", help="extra memory heads' initial half-lives (events), comma list")
ap.add_argument("--selective", action="store_true", help="trunk branches set their own clock")
ap.add_argument("--mlp", type=int, default=0, help="channel MLP expansion in every branch (0 = off)")
ap.add_argument("--attn_every", type=int, default=0, help="phase attention in the F branch of every k-th block (0 = off)")
ap.add_argument("--attn_heads", type=int, default=4)
ap.add_argument("--slow_copy_only", action="store_true", help="slow memory heads read only through the copy read-out")
ap.add_argument("--anchor", action="store_true")
ap.add_argument("--events", type=float, default=0, help="if > 0: train on exactly this many events (schedule over events)")
ap.add_argument("--B", type=int, default=16); ap.add_argument("--T", type=int, default=256)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--mix", default="wiki:0.55,text:0.1,weather:0.09,grid:0.09,market:0.08,audio:0.09")
ap.add_argument("--carry", type=float, default=0.0, help="fraction of wiki rows that continue their stretch with carried state")
ap.add_argument("--carry_len", type=int, default=16, help="segments per stretch before a carried row restarts")
ap.add_argument("--minutes", type=float, default=300); ap.add_argument("--rounds", type=int, default=1)
ap.add_argument("--eval_every", type=float, default=30)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", os.cpu_count() or 4)))
ap.add_argument("--resume_from_run", default="")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out_root", default="runs/oll")
ap.add_argument("--ckpt_dir", default="ckpt_upload", help="resumable state (a Modal volume path on GPUs)")
ap.add_argument("--wt103", default="data/wt103")
ap.add_argument("--big", default="", help="root of the large corpus (gpu/bigdata.py): enables domains web and series")
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
dev = a.device
if dev == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    Oll.CHECKPOINT = True
OUT = os.path.join(a.out_root, a.tag)
CK = os.path.join(a.ckpt_dir, a.tag, "state.pt")
os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.dirname(CK), exist_ok=True)
if not os.path.exists(os.path.join(a.wt103, "val.bin")):
    import subprocess
    subprocess.run([sys.executable, "data/build_wikitext.py"], check=True)
    if a.wt103 != "data/wt103":
        import shutil
        shutil.copytree("data/wt103", a.wt103, dirs_exist_ok=True)
wtr = np.memmap(os.path.join(a.wt103, "train.bin"), dtype=np.uint8, mode="r")
wva = np.fromfile(os.path.join(a.wt103, "val.bin"), dtype=np.uint8)
TXT = SID["text"]
v4 = RealData("train")
big = None
if a.big:
    from pfm.bigworld import BigData, make_batch_big, STREAMS_BIG
    big = BigData(a.big, "train")
mix = {k: float(v) for k, v in (x.split(":") for x in a.mix.split(","))}
doms, probs = list(mix), np.array(list(mix.values())) / sum(mix.values())

hl = tuple(float(v) for v in a.halflife.split(",") if v)
STREAMS = STREAMS_BIG if a.big else STREAMS_REAL
m = Oll(STREAMS, R=a.R, L=a.L, M=a.M, RM=a.RM, mem_heads=a.heads, head_halflife=hl, seed=a.seed, selective=a.selective,
        mlp=a.mlp, attn_every=a.attn_every, attn_heads=a.attn_heads, slow_in_trunk=not a.slow_copy_only, anchor=a.anchor).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.01)
NP = sum(p.numel() for p in m.parameters())
budget = a.rounds * a.minutes * 60
state = dict(step=0, train_sec=0.0, text_bytes=0, events=0, round=0, curve=[])
for p in (CK, os.path.join("ckpt_restore", a.tag, "state.pt")):
    if os.path.exists(p):
        ck = torch.load(p, map_location=dev, weights_only=False)
        m.load_state_dict(ck["model"]); state = ck["state"]
        try:
            opt.load_state_dict(ck["opt"])
        except (ValueError, KeyError) as e:  # an older parameter layout (converted exactly above): fresh optimizer moments
            print("optimizer state not loadable, restarting its moments:", str(e)[:120], flush=True)
        print("resumed", p, {k: v for k, v in state.items() if k != "curve"}, flush=True)
        break
rng = np.random.default_rng(a.seed + 1000 * state["round"])
state["round"] += 1


def text_batch(src, starts, T):
    X = torch.tensor(np.stack([np.asarray(src[i:i + T + 1]) for i in starts]).astype(np.float64), device=dev)
    x, y = X[:, :-1], X[:, 1:]
    s = torch.full(x.shape, TXT, device=dev)
    one = torch.ones(x.shape, device=dev); nan = torch.full(x.shape, float("nan"), dtype=torch.float64, device=dev)
    mask = torch.ones(x.shape, dtype=torch.bool, device=dev)
    return dict(x=x, s=s, dt=one, q=one, y=y, s_out=s, mask=mask, t_in=nan, t_out=nan)


def loss_on(b, st=None, need_state=False):
    h, ha, new = m.forward_seq(b["x"], b["s"], b["dt"], b["q"], b["t_in"], b["t_out"], st, None, need_state)
    w_, c_ = m.anticipation_nll(ha, b["s_out"], b["q"])
    l = m.nll(h, b["s_out"], b["y"])
    mk = b["mask"].float()
    return (l * mk).sum() / mk.sum(), ((w_ + c_) * mk).sum() / mk.sum(), l, new


def cat_state(s1, s2):
    out = {}
    for k, v in s1.items():
        if k.startswith("_"):
            continue
        if isinstance(v, list):
            out[k] = [torch.cat([x, y], 0) for x, y in zip(v, s2[k])]
        elif k in ("S", "klast", "Km"):
            out[k] = torch.cat([v, s2[k]], 1)
        else:
            out[k] = torch.cat([v, s2[k]], 0)
    return out


VAL_IDX = np.random.default_rng(12345).integers(0, len(wva) - 257, 64)


@torch.no_grad()
def evaluate():
    m.eval()
    tot = []
    for i in range(0, 64, 16):
        b = text_batch(wva, VAL_IDX[i:i + 16], 256)
        _, _, l, _ = loss_on(b)
        tot.append(float(l[:, 8:].mean()))
    res = dict(wiki_val_bpb=float(np.mean(tot)) / math.log(2))
    ev = fixed_eval_set("val")
    for d, b in ev.items():
        b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        h, _, _ = m.forward_seq(b["x"], b["s"], b["dt"], b["q"], b["t_in"], b["t_out"], None, None, False)
        l = m.nll(h, b["s_out"], b["y"])
        v = float((l * b["mask"]).sum() / b["mask"].sum())
        res["v4_val_" + d] = v / math.log(2) if d == "text" else v
    m.train()
    return res


print(f"{a.tag}: Oll params {NP}, round {state['round']}/{a.rounds}, device {dev}", flush=True)
nc = int(round(a.carry * a.B))
car_pos = rng.integers(0, len(wtr) - a.carry_len * a.T - 2, nc) if nc else None
car_age = (np.arange(nc) * a.carry_len // max(nc, 1)) if nc else None   # staggered restarts
car_st = None
t_round, last_eval = time.time(), time.time()
def more():
    return state["events"] < a.events if a.events > 0 else state["train_sec"] < budget


while time.time() - t_round < a.minutes * 60 and more():
    t1 = time.time()
    frac = min(1.0, state["events"] / a.events) if a.events > 0 else min(1.0, state["train_sec"] / budget)
    for g in opt.param_groups:
        g["lr"] = a.lr * min(1, (state["step"] + 1) / 300) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
    d = doms[int(rng.choice(len(doms), p=probs))]
    if d == "wiki":
        fresh = rng.integers(0, len(wtr) - a.T - 1, a.B - nc)
        if nc:
            restart = car_age % a.carry_len == 0
            car_pos = np.where(restart, rng.integers(0, len(wtr) - a.carry_len * a.T - 2, nc), car_pos)
            b = text_batch(wtr, np.concatenate([car_pos, fresh]), a.T)
            st0 = m.init_state(nc) if car_st is None else car_st
            if car_st is not None and restart.any():
                z = m.init_state(nc); keep = torch.tensor(~restart, device=dev)
                st0 = {k: ([torch.where(keep.view(-1, *[1] * (x.dim() - 1)), x, zz) for x, zz in zip(v, z[k])] if isinstance(v, list) else
                           (torch.where(keep.view(1, -1, *[1] * (v.dim() - 2)), v, z[k]) if k in ("S", "klast", "Km") else
                            torch.where(keep.view(-1, *[1] * (v.dim() - 1)), v, z[k])))
                       for k, v in st0.items() if not k.startswith("_")}
            st = cat_state(st0, m.init_state(a.B - nc))
            lv, la, _, new = loss_on(b, st, need_state=True)
            car_st = m.detach_state(Oll.select_state(new, torch.arange(nc, device=dev)))
            car_pos = car_pos + a.T; car_age = car_age + 1
        else:
            b = text_batch(wtr, fresh, a.T)
            lv, la, _, _ = loss_on(b)
        state["text_bytes"] += a.B * a.T
    else:
        b = make_batch_big(big, rng, a.B, a.T, d, dev) if d in ("web", "series") else make_batch(v4, rng, a.B, a.T, [d], dev)
        lv, la, _, _ = loss_on(b)
        if d in ("text", "web"):
            state["text_bytes"] += a.B * a.T
    loss = lv + la
    if not torch.isfinite(loss):
        print("non-finite loss skipped", d, flush=True); state["step"] += 1; continue
    opt.zero_grad(set_to_none=True); loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    if torch.isfinite(gn):
        opt.step()
    state["step"] += 1; state["events"] += a.B * a.T; state["train_sec"] += time.time() - t1
    if state["step"] % 100 == 0:
        print(dict(step=state["step"], d=d, loss=round(float(lv), 3), hours=round(state["train_sec"] / 3600, 2),
                   text_MB=round(state["text_bytes"] / 1e6, 1)), flush=True)
    if time.time() - last_eval > a.eval_every * 60:
        last_eval = time.time()
        state["curve"].append(dict(step=state["step"], hours=state["train_sec"] / 3600, text_bytes=state["text_bytes"], events=state["events"], **evaluate()))
        print("EVAL", state["curve"][-1], flush=True)

state["curve"].append(dict(step=state["step"], hours=state["train_sec"] / 3600, text_bytes=state["text_bytes"], events=state["events"], **evaluate()))
print("EVAL", state["curve"][-1], flush=True)
torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), state=state, args=vars(a)), CK)
done = (state["events"] >= a.events) if a.events > 0 else (state["train_sec"] >= budget - 60 or state["round"] >= a.rounds)
json.dump(dict(args=vars(a), params=NP, config=m.config, round=state["round"], done=done, curve=state["curve"]),
          open(os.path.join(OUT, "progress.json"), "w"), indent=1)
if done:
    torch.save(dict(config=m.config, model=m.state_dict(), args=vars(a), curve=state["curve"]), os.path.join(OUT, "model.pt"))
elif os.environ.get("GITHUB_RUN_ID"):
    argv, skip = [], False
    for x in sys.argv[1:]:
        if skip:
            skip = False; continue
        if x == "--resume_from_run":
            skip = True; continue
        argv.append(x)
    json.dump(["python3 train_oll.py " + " ".join(shlex.quote(x) for x in argv) + f" --resume_from_run {os.environ['GITHUB_RUN_ID']}"],
              open("chain_next.json", "w"))
