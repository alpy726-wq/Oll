"""Pretraining of the one model on TPUs (Kaggle v5e-8 / v3-8) or any JAX device: English web text, math, code,
Wikipedia, books, streamed from the Hugging Face hub (oll_jax/data.py). Data parallel over all local devices.

Resumable across sessions: every --save_every minutes the full training state is written to --ckpt_dir (on Kaggle:
/kaggle/working, which becomes the notebook's output; attach it as an input of the next session and pass --resume).
Alongside, model.pt holds the weights in the PyTorch format of pfm/oll.py, ready for pfm/life.py.

  python -m oll_jax.train --size m --bytes 4e9 --ckpt_dir /kaggle/working/ckpt [--resume /kaggle/input/<prev>/ckpt]"""
import argparse, json, math, os, pickle, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import optax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from oll_jax import model as J
from oll_jax.convert import from_torch, to_torch
from oll_jax.data import Corpus, StreamRows

from oll_jax.train_sizes import SIZES, FEATURES, build

ap = argparse.ArgumentParser()
ap.add_argument("--size", default="m", choices=list(SIZES))
ap.add_argument("--RM", type=int, default=FEATURES["RM"])
ap.add_argument("--orders", default=FEATURES["orders"])
ap.add_argument("--heads", type=int, default=FEATURES["heads"]); ap.add_argument("--halflife", type=float, default=FEATURES["halflife"])
ap.add_argument("--mlp", type=int, default=FEATURES["mlp"]); ap.add_argument("--attn_every", type=int, default=FEATURES["attn_every"])
ap.add_argument("--T", type=int, default=512); ap.add_argument("--batch", type=int, default=64, help="global batch (windows)")
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--warmup", type=int, default=1000)
ap.add_argument("--bytes", type=float, default=4e9, help="training budget in bytes (the schedule spans it)")
ap.add_argument("--minutes", type=float, default=700, help="stop this session after this long (Kaggle: 12 h limit)")
ap.add_argument("--save_every", type=float, default=30)
ap.add_argument("--eval_every", type=int, default=500)
ap.add_argument("--ckpt_dir", default="/kaggle/working/ckpt"); ap.add_argument("--resume", default="")
ap.add_argument("--cache", default="/tmp/oll_data"); ap.add_argument("--buf_mb", type=int, default=1024)
ap.add_argument("--precision", default="default", choices=["default", "high", "highest"])
ap.add_argument("--accum", type=int, default=1, help="gradient accumulation (micro-batches per update)")
ap.add_argument("--carry_rows", type=int, default=0, help="rows per step reading long stretches with the state carried "
                "(-1: batch/4). Off by default: on the proxies, carried-state training made the model worse, even when it is "
                "evaluated with a carried state (runs/pretrain/oll/MEMORY_DECISION.md)")
ap.add_argument("--stretch", type=int, default=32, help="segments per stretch before a carried row restarts")
ap.add_argument("--long", default="0.1:2048", help="final fraction of the bytes trained at a longer window: frac:T")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tiny_data", action="store_true", help="two small datasets instead of the corpus (pipeline test)")
a = ap.parse_args()
jax.config.update("jax_default_matmul_precision", a.precision)

import torch
tm = build(a.size, RM=a.RM, orders=a.orders, heads=a.heads, halflife=a.halflife, mlp=a.mlp, attn_every=a.attn_every, seed=a.seed)
C, CFG = J.constants(tm), J.config_of(tm)
NP = sum(p.numel() for p in tm.parameters())
os.makedirs(a.ckpt_dir, exist_ok=True)

devs = jax.devices()
mesh = Mesh(np.array(devs), ("data",))
rep, shard = NamedSharding(mesh, P()), NamedSharding(mesh, P("data"))
assert a.batch % len(devs) == 0
steps_total = int(a.bytes // (a.accum * a.batch * a.T))
sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, a.warmup, max(steps_total, a.warmup + 1), end_value=0.1 * a.lr)
# weight decay only on weight matrices (as for linear layers everywhere); never on dynamics, phases, gains, scales,
# log-weights or the per-prime 2x2 maps (they are not weights pulled towards zero: their zero is not a neutral value)
DECAY = (".W.V", ".m1.weight", ".m2.weight", ".wq", ".wk", ".wv", ".wo", "gate_h.weight", ".sync.kp", ".sync.kq")
decay_mask = lambda p: {k: any(k.endswith(d) for d in DECAY) for k in p}
opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=0.01, mask=decay_mask))

params = {k: jnp.asarray(v) for k, v in from_torch(tm).items()}
meta = dict(step=0, bytes=0, curve=[], sessions=0, seconds=0.0)
opt_state = opt.init(params)
for d in [x for x in (a.ckpt_dir, a.resume) if x]:
    f = os.path.join(d, "state.pkl")
    if os.path.exists(f):
        st = pickle.load(open(f, "rb"))
        params = {k: jnp.asarray(v) for k, v in st["params"].items()}
        opt_state = jax.tree_util.tree_map(jnp.asarray, st["opt_state"])
        meta = st["meta"]
        print("resumed from", f, {k: meta[k] for k in ("step", "bytes", "sessions")}, flush=True)
        break
meta["sessions"] += 1
prior_seconds = meta["seconds"]
params = jax.device_put(params, rep)
opt_state = jax.device_put(opt_state, rep)


def loss_fn(p, xb):
    l = J.nll(p, C, CFG, xb[:, :-1], xb[:, 1:])
    return l[:, 8:].mean()


NC = (a.batch // 4 if a.carry_rows < 0 else a.carry_rows) // len(devs) * len(devs)
assert NC == 0 or a.accum == 1, "carried rows need accum 1"


def state_sharding(st):
    return {k: ([NamedSharding(mesh, P("data")) for _ in v] if isinstance(v, list) else
                NamedSharding(mesh, P(None, "data")) if k in ("S", "Km", "klast") else NamedSharding(mesh, P("data"))) for k, v in st.items()}


@jax.jit
def train_step_carry(p, s, xf, xc, st, reset):
    """fresh windows (xf) and carried rows (xc, continuing from st; rows with reset start from zero); the state is
    not differentiated across steps (truncated backpropagation through time, as for every recurrent LM)"""
    z = J.init_state(C, CFG, xc.shape[0])
    sel = lambda new, old, ax: jnp.where(reset.reshape([-1 if i == ax else 1 for i in range(new.ndim)]), new, old)
    st = {k: ([sel(zz, v, 0) for zz, v in zip(z[k], st[k])] if isinstance(st[k], list) else
              sel(z[k], st[k], 1 if k in ("S", "Km", "klast") else 0)) for k in st}

    def lf(q):
        lf_ = J.nll(q, C, CFG, xf[:, :-1], xf[:, 1:])[:, 8:]
        lc_, new = J.nll_state(q, C, CFG, xc[:, :-1], xc[:, 1:], st)
        nf, nc = lf_.size, lc_.size
        return (lf_.sum() + lc_.sum()) / (nf + nc), (new, lc_.mean())
    (loss, (new, lcar)), g = jax.value_and_grad(lf, has_aux=True)(p)
    gn = optax.global_norm(g)
    ok = jnp.isfinite(loss) & jnp.isfinite(gn)
    up, s2 = opt.update(g, s, p)
    keep = lambda n_, o_: jax.tree_util.tree_map(lambda x, y: jnp.where(ok, x, y), n_, o_)
    return keep(optax.apply_updates(p, up), p), keep(s2, s), loss, gn, ok, jax.lax.stop_gradient(new), lcar


@jax.jit
def train_step(p, s, xbs):
    """xbs (accum, B, T+1): gradients averaged over micro-batches; a step whose loss or gradient is not finite is
    skipped (parameters and optimizer state unchanged) and counted"""
    def micro(carry, xb):
        l, g = jax.value_and_grad(loss_fn)(p, xb)
        return jax.tree_util.tree_map(jnp.add, carry, (l, g)), None
    zero = (jnp.zeros(()), jax.tree_util.tree_map(jnp.zeros_like, p))
    (loss, g), _ = jax.lax.scan(micro, zero, xbs)
    n = xbs.shape[0]
    loss, g = loss / n, jax.tree_util.tree_map(lambda v: v / n, g)
    gn = optax.global_norm(g)
    ok = jnp.isfinite(loss) & jnp.isfinite(gn)
    up, s2 = opt.update(g, s, p)
    p2 = optax.apply_updates(p, up)
    keep = lambda new, old: jax.tree_util.tree_map(lambda x, y: jnp.where(ok, x, y), new, old)
    return keep(p2, p), keep(s2, s), loss, gn, ok


@jax.jit
def eval_loss(p, xb):
    return J.nll(p, C, CFG, xb[:, :-1], xb[:, 1:])[:, 8:].mean()


def save():
    st = dict(params=jax.device_get(params), opt_state=jax.device_get(opt_state), meta=meta,
              args=vars(a), config=CFG)
    meta["seconds"] = prior_seconds + time.time() - t0
    tmp = os.path.join(a.ckpt_dir, "state.pkl.tmp")
    pickle.dump(st, open(tmp, "wb")); os.replace(tmp, os.path.join(a.ckpt_dir, "state.pkl"))
    to_torch(tm, st["params"])
    torch.save(dict(config=tm.config, model=tm.state_dict(), meta={k: meta[k] for k in ("step", "bytes")}), os.path.join(a.ckpt_dir, "model.pt"))
    json.dump(dict(params=NP, size=a.size, devices=len(devs), meta=meta), open(os.path.join(a.ckpt_dir, "progress.json"), "w"), indent=1)


print(f"Oll {a.size}: {NP / 1e6:.1f}M params, {len(devs)} x {devs[0].device_kind}, global batch {a.batch} x {a.T} bytes, "
      f"{steps_total} steps for {a.bytes / 1e9:.1f} GB", flush=True)
tiny = {"gsm": ("openai/gsm8k", "main", ".parquet", "question", 1.0), "sci": ("allenai/sciq", "data", ".parquet", "support", 1.0)}
data = Corpus(cache=a.cache, buf_mb=a.buf_mb, seed=a.seed + meta["sessions"], sources=tiny if a.tiny_data else None,
              min_fill_mb=0 if a.tiny_data else 64)
val = data.validation(a.cache, per_source_bytes=(a.T + 1) * 32)
VAL = {k: jax.device_put(np.stack([v[i * (a.T + 1):(i + 1) * (a.T + 1)] for i in range(32)]).astype(np.int32), shard) for k, v in val.items()}
t0, t_save, t_log = time.time(), time.time(), time.time()
seen = 0
long_frac, long_T = float(a.long.split(":")[0]), int(a.long.split(":")[1])
meta.setdefault("skipped", 0)
rows = StreamRows(data, NC, a.stretch, seed=a.seed + meta["sessions"]) if NC else None
cstate = jax.device_put(J.init_state(C, CFG, NC), state_sharding(J.init_state(C, CFG, NC))) if NC else None
lcar = float("nan")
while meta["step"] < steps_total and time.time() - t0 < a.minutes * 60:
    T_now = long_T if meta["bytes"] >= (1 - long_frac) * a.bytes else a.T          # long-context stage at the end
    B_now = max(len(devs), a.batch * a.T // T_now)                                  # same bytes per step
    if NC:
        nf = max(len(devs), (B_now - NC * T_now // a.T) // len(devs) * len(devs)) if T_now == a.T else max(len(devs), B_now - NC)
        xf = jax.device_put(data.batch(nf, T_now)[0].astype(np.int32), shard)
        xc_np, rs = rows.next(T_now)
        xc = jax.device_put(xc_np.astype(np.int32), shard); rs = jax.device_put(rs, shard)
        params, opt_state, loss, gn, ok, cstate, lcar = train_step_carry(params, opt_state, xf, xc, cstate, rs)
        B_now = nf + NC
    else:
        xb = np.stack([data.batch(B_now, T_now)[0] for _ in range(a.accum)]).astype(np.int32)
        xb = jax.device_put(xb, NamedSharding(mesh, P(None, "data")))
        params, opt_state, loss, gn, ok = train_step(params, opt_state, xb)
    if not bool(ok):
        meta["skipped"] += 1; print("non-finite step skipped", meta["step"], flush=True)
    meta["step"] += 1; meta["bytes"] += a.accum * B_now * T_now; seen += a.accum * B_now * T_now
    if meta["step"] % 50 == 0:
        dt = time.time() - t_log; t_log = time.time()
        print(dict(step=meta["step"], T=T_now, bpb=round(float(loss) / math.log(2), 3), carried_bpb=round(float(lcar) / math.log(2), 3),
                   gnorm=round(float(gn), 2), skipped=meta["skipped"],
                   lr=float(sched(meta["step"])), GB=round(meta["bytes"] / 1e9, 3), bytes_per_s=int(seen / dt)), flush=True)
        seen = 0
    if meta["step"] % a.eval_every == 0 or meta["step"] == 1:
        ev = {k: float(eval_loss(params, v)) / math.log(2) for k, v in VAL.items()}
        meta["curve"].append(dict(step=meta["step"], bytes=meta["bytes"], hours=(prior_seconds + time.time() - t0) / 3600,
                                  val_bpb=ev, data=data.stats()))
        print("EVAL", json.dumps(meta["curve"][-1]), flush=True)
    if time.time() - t_save > a.save_every * 60:
        t_save = time.time()
        save(); print("saved", meta["step"], flush=True)
save()
print("session done", {k: meta[k] for k in ("step", "bytes", "sessions")}, flush=True)
