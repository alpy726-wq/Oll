"""Verification of the one model (pfm/oll.py), claims A1-A6 and B1-B8 of CLAIMS.md. Every check prints PASS/FAIL with
the measured number. With --ckpt the mechanical checks also run on those trained weights (claim C10).
Run: python3 audit/verify_oll.py [--ckpt runs/.../model.pt] [--device cuda] [--out audit/verify_oll_results.json]"""
import argparse, copy, json, math, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pfm.basis import first_primes
from pfm.one import OneMachine, PHASE_PARAMS
from pfm.oll import Oll, conv_seq, _scan2
from pfm.continuous import CTConv
from pfm.realworld import STREAMS_REAL, SID, RealData, make_batch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="")
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default="audit/verify_oll_results.json")
a = ap.parse_args()
torch.manual_seed(0)
rng = np.random.default_rng(1)
R_ = {}


def check(name, ok, **vals):
    R_[name] = dict(status="PASS" if ok else "FAIL", **{k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) and not isinstance(v, bool) else v) for k, v in vals.items()})
    print(("PASS " if ok else "FAIL ") + name, {k: (f"{float(v):.3g}" if isinstance(v, (float, np.floating)) else v) for k, v in vals.items()}, flush=True)


def rel(x, y):
    x, y = x.detach(), y.detach()
    if x.is_complex() or y.is_complex():
        x, y = x.to(torch.complex128), y.to(torch.complex128)
    else:
        x, y = x.double(), y.double()
    return float((x - y).abs().max() / (y.abs().max() + 1e-12))


def live(m, scale=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)
    return m


KW = dict(R=32, L=2, M=4, RM=128, mem_orders=(1, 4, 8, 12), copy_out=True, clock=True, seasonal=True, anticipate=True)
data = RealData("val")
batch = lambda dom, B=3, T=40, seed=0: make_batch(data, np.random.default_rng(seed), B, T, [dom])

# ------------------------------------------------------------------ A. representation
p = first_primes(2048); f = np.sqrt(p); A = p ** -0.5
b = lambda x: A * np.exp(2j * np.pi * ((np.outer(np.atleast_1d(x), f)) % 1.0))
x, y = rng.uniform(-1e5, 1e5, 300), rng.uniform(-1e5, 1e5, 300)
d_ = np.abs(b(x) * b(y) - A * b(x + y)).max()
check("A1 group law b(x)b(y) = A b(x+y)", d_ < 1e-8, max_abs_dev=d_)
n2 = (np.abs(b(rng.uniform(-1e4, 1e4, 300))) ** 2).sum(1)
check("A2 constant norm = sum 1/p", np.ptp(n2) < 1e-9 and abs(n2.mean() - (1 / p).sum()) < 1e-9, spread=np.ptp(n2))
g = np.array([np.vdot(b(xx + 7.0)[0], b(xx)[0]).real for xx in rng.uniform(-1e4, 1e4, 100)])
closed = (np.cos(2 * np.pi * 7 * f) / p).sum()
check("A3 Gram depends on x - y only (closed form)", np.abs(g - closed).max() < 1e-8, max_dev=np.abs(g - closed).max())
r1 = 1 - np.real(np.vdot(b(3.3)[0], b(3.3 + 1e-4)[0])) / n2.mean(); r2 = 1 - np.real(np.vdot(b(3.3)[0], b(3.3 + 1e-5)[0])) / n2.mean()
check("A4 continuity 1-cos ~ delta^2 (ratio for 10x delta = 100)", abs(r1 / r2 - 100) < 1, ratio=r1 / r2)
m = Oll(STREAMS_REAL, R=64, L=1, M=2, RM=64).double()
xs = torch.tensor(rng.uniform(-1.5, 1.5, 64))
worst = 0.0
with torch.no_grad():
    for i, st in enumerate(STREAMS_REAL):
        ph = m.phases(xs, torch.full((64,), i))
        z = torch.polar(torch.ones_like(ph), ph) * torch.exp(-1j * m.psi[i])         # unbind the role
        ref = torch.exp(2j * math.pi * torch.frac(xs[:, None] * m.f / st.scale))
        worst = max(worst, float((z - ref).abs().max()))
check("A5 typed streams: unbinding a stream's role recovers the plain code exactly (every stream)", worst < 1e-12, max_dev=worst)
sm = first_primes(60).astype(int)
nm = [(int(np.prod(rng.choice(sm[:12], 3))), int(np.prod(rng.choice(sm[:12], 3)))) for _ in range(200)]
with torch.no_grad():
    lhs = m.integer_phase(torch.tensor([n * k for n, k in nm], dtype=torch.float64))
    rhs = m.integer_phase(torch.tensor([n for n, _ in nm], dtype=torch.float64)) + m.integer_phase(torch.tensor([k for _, k in nm], dtype=torch.float64))
check("A6 integer channel: phase(n*m) = phase(n) + phase(m)", float((lhs - rhs).abs().max()) < 1e-9, max_dev=float((lhs - rhs).abs().max()))


# ------------------------------------------------------------------ B. mechanics
def loss_grads(model, bt):
    h, ha = model.forward_all(bt["x"], bt["s"], bt["dt"], bt["q"], t_in=bt["t_in"], t_out=bt["t_out"])
    w, c = model.anticipation_nll(ha, bt["s_out"], bt["q"])
    l = model.nll(h, bt["s_out"], bt["y"]) + w + c
    model.zero_grad(); ((l * bt["mask"]).sum() / bt["mask"].sum()).backward()
    return h, l, {n: q.grad.clone() for n, q in model.named_parameters() if q.grad is not None}


ref = live(OneMachine(STREAMS_REAL, **KW)); new = Oll(STREAMS_REAL, chunk=16, **KW); new.load_state_dict(ref.state_dict())
wv, wg = 0.0, 0.0
for dom in ("text", "weather", "grid", "market", "audio"):
    bt = batch(dom)
    h0, l0, g0 = loss_grads(ref, bt); h1, l1, g1 = loss_grads(new, bt)
    wv = max(wv, rel(h1, h0), rel(l1, l0))
    gmax = max(float(v.abs().max()) for v in g0.values())
    for n_ in set(g0) | set(g1):
        a0 = g0.get(n_, torch.zeros(1)); a1 = g1.get(n_, torch.zeros_like(a0))
        wg = max(wg, float((a1 - a0).abs().max()) / max(float(a0.abs().max()), 1e-4 * gmax))
check("B1 Oll == reference OneMachine, values (5 domains)", wv < 2e-4, max_rel_dev=wv)
check("B1 Oll == reference OneMachine, gradients of every parameter (5 domains)", wg < 2e-3, max_rel_dev=wg)


def seg_checks(model, tag, doms=("text", "weather", "market")):
    w1, w2 = 0.0, 0.0
    model.eval()
    with torch.no_grad():
        for dom in doms:
            bt = batch(dom, T=37, seed=3)
            dv = bt["x"].device
            bt = {k: (v.to(next(model.parameters()).device) if torch.is_tensor(v) else v) for k, v in bt.items()}
            h, _, _ = model.forward_seq(bt["x"], bt["s"], bt["dt"], bt["q"], bt["t_in"], bt["t_out"])
            st, hs = None, []
            for p0, p1 in ((0, 13), (13, 14), (14, 37)):
                sl = lambda k: bt[k][:, p0:p1]
                h_, _, st = model.forward_seq(sl("x"), sl("s"), sl("dt"), sl("q"), sl("t_in"), sl("t_out"), st); hs.append(h_)
            w1 = max(w1, rel(torch.cat(hs, 1), h))
            st, hs = model.init_state(bt["x"].shape[0]), []
            for t in range(37):
                h_, st = model.step(bt["x"][:, t], bt["s"][:, t], bt["dt"][:, t], bt["q"][:, t], st, t_in=bt["t_in"][:, t], t_out=bt["t_out"][:, t]); hs.append(h_)
            w2 = max(w2, rel(torch.stack(hs, 1), h))
    check(f"B2 {tag}: segments == whole pass", w1 < 2e-4, max_rel_dev=w1)
    check(f"B2 {tag}: one event at a time (constant-size state) == whole pass", w2 < 2e-4, max_rel_dev=w2)


seg_checks(live(Oll(STREAMS_REAL, chunk=8, **KW), seed=1), "random weights")
seg_checks(live(Oll(STREAMS_REAL, chunk=8, mem_heads=3, **KW), seed=2), "random weights, 3 memory timescales")

c = live(CTConv(16, 4), 0.1, seed=3)
with torch.no_grad():
    a_, cc = c.a_cc()
    s0 = torch.randn(2, 16, 4, dtype=torch.complex64)
    one = lambda dt: torch.exp(a_ * dt) * s0
    d_ = float((torch.exp(a_ * 0.7) * one(1.9) - one(2.6)).abs().max())
check("B3 continuous time: advancing 1.9 then 0.7 == advancing 2.6 (semigroup)", d_ < 1e-5, max_abs_dev=d_)
with torch.no_grad():
    u = torch.randn(3, 50, 16); dt = torch.full((3, 50), 0.7); q = torch.full((3, 50), 0.3)
    y_fft, s_fft = conv_seq(c, u, dt, q, s0[:1].expand(3, 16, 4).contiguous())
    s_scan = _scan2(u, dt, a_, s0[:1].expand(3, 16, 4).contiguous())
    y_scan = (s_scan * (cc[None, None] * torch.exp(q[..., None, None] * a_))).sum(-1).real
check("B3 FFT path (regular clock) == scan path, with an initial state", rel(y_fft, y_scan) < 1e-4 and rel(s_fft, s_scan[:, -1]) < 1e-4,
      rel_dev=max(rel(y_fft, y_scan), rel(s_fft, s_scan[:, -1])))


def inverse_check(model, tag):
    md = copy.deepcopy(model).double().eval()
    bt = batch("weather", T=64, seed=11)
    with torch.no_grad():
        e = md.embed(bt["x"], bt["s"], bt["dt"]).double()
        hh = md.trunk_from(e, bt["dt"].double(), bt["q"].double())
        err = float((md.inverse(hh, bt["dt"].double(), bt["q"].double()) - e).norm() / e.norm())
    check(f"B4 {tag}: the trunk inverts (float64)", err < 1e-9, rel_err=err)


inverse_check(live(Oll(STREAMS_REAL, **KW), seed=4), "random weights")


def norm_check(model, tag):
    model.eval()
    D = 4 * model.R + 1
    h = torch.randn(4, D, generator=torch.Generator().manual_seed(5))
    grid = torch.linspace(-1.5, 1.5, 20001, dtype=torch.float64)
    worst_c, worst_d = 0.0, 0.0
    with torch.no_grad():
        for i, st in enumerate(STREAMS_REAL):
            if st.kind == "continuous":
                hh = h[:, None].expand(4, len(grid), D).reshape(-1, D)
                l = model.nll(hh, torch.full((hh.shape[0],), i), grid.repeat(4)).view(4, -1)
                worst_c = max(worst_c, float((torch.trapezoid(torch.exp(-l.double()), grid, dim=-1) - 1).abs().max()))
            else:
                worst_d = max(worst_d, float((model.symbol_logp(h, i).exp().sum(-1) - 1).abs().max()))
    check(f"B5 {tag}: every continuous density integrates to 1", worst_c < 1e-3, worst_abs_err=worst_c)
    check(f"B5 {tag}: every discrete distribution sums to 1", worst_d < 1e-4, worst_abs_err=worst_d)


norm_check(live(Oll(STREAMS_REAL, **KW), seed=6), "random weights")

me = live(Oll(STREAMS_REAL, chunk=16, mem_heads=2, **KW), seed=7).eval()
bt = batch("text", B=2, T=60, seed=7)
xx, ss, dd = bt["x"], bt["s"], bt["dt"]
nan = torch.full(xx.shape, float("nan"), dtype=torch.float64)
with torch.no_grad():
    _, _, stA = me.forward_seq(xx[:, :20], ss[:, :20], dd[:, :20], dd[:, :20], nan[:, :20], nan[:, :20])
    delta, _ = me.memory_delta(xx[:, 20:35], ss[:, 20:35], dd[:, 20:35], stA, nan[:, 20:35], nan[:, 20:35])
    _, _, stB = me.forward_seq(xx[:, 20:35], ss[:, 20:35], dd[:, 20:35], dd[:, 20:35], nan[:, 20:35], nan[:, 20:35], stA)
    _, _, stC = me.forward_seq(xx[:, 35:], ss[:, 35:], dd[:, 35:], dd[:, 35:], nan[:, 35:], nan[:, 35:], stB)
    er = me.erase(stC, delta, float(dd[:, 35:].sum(1).max()))
    wgt = torch.ones(xx.shape); wgt[:, 20:35] = 0.0
    _, _, never = me.forward_seq(xx, ss, dd, dd, nan, nan, None, wgt)
dev_ = max(rel(er["S"], never["S"]), rel(er["Km"], never["Km"]))
check("B6 erase: removing a segment's writes == never having written it (memory and familiarity)", dev_ < 1e-4 and rel(stC["S"], never["S"]) > 1e-2,
      rel_dev=dev_, segment_effect=rel(stC["S"], never["S"]))

ma = live(Oll(STREAMS_REAL, **KW), seed=8).eval()
bt = batch("grid", seed=9)
base = ma.phase_state()
with torch.no_grad():
    h0 = ma(bt["x"], bt["s"], bt["dt"], bt["q"], t_in=bt["t_in"], t_out=bt["t_out"])
    for q_ in ma.phase_parameters():
        q_.add_(0.1)
    h1 = ma(bt["x"], bt["s"], bt["dt"], bt["q"], t_in=bt["t_in"], t_out=bt["t_out"])
    ma.load_state_dict(base, strict=False)
    h2 = ma(bt["x"], bt["s"], bt["dt"], bt["q"], t_in=bt["t_in"], t_out=bt["t_out"])
nad = sum(q_.numel() for q_ in ma.phase_parameters()); ntot = sum(q_.numel() for q_ in ma.parameters())
check("B7 adapter: removing it restores the base exactly", rel(h1, h0) > 1e-3 and float((h2 - h0).abs().max()) == 0.0,
      adapter_effect=rel(h1, h0), restore_max_abs_dev=float((h2 - h0).abs().max()), adapter_share_of_params=nad / ntot)

if torch.cuda.is_available():
    mg = live(Oll(STREAMS_REAL, chunk=16, **KW), seed=10)
    mc = copy.deepcopy(mg)
    mg = mg.cuda()
    wv, wg = 0.0, 0.0
    for dom in ("text", "weather", "grid", "market", "audio"):
        bt = batch(dom)
        btg = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in bt.items()}
        h0, l0, g0 = loss_grads(mc, bt); h1, l1, g1 = loss_grads(mg, btg)
        wv = max(wv, rel(h1.cpu(), h0), rel(l1.cpu(), l0))
        gmax = max(float(v.abs().max()) for v in g0.values())
        for n_ in g0:
            wg = max(wg, float((g1[n_].cpu() - g0[n_]).abs().max()) / max(float(g0[n_].abs().max()), 1e-4 * gmax))
    check("B8 GPU == CPU, values (5 domains)", wv < 1e-3, max_rel_dev=wv, gpu=torch.cuda.get_device_name())
    check("B8 GPU == CPU, gradients (5 domains)", wg < 1e-2, max_rel_dev=wg)
else:
    R_["B8 GPU == CPU"] = dict(status="NOT RUN", reason="no GPU in this environment")
    print("NOT RUN B8 GPU == CPU (no GPU here)")

# ------------------------------------------------------------------ C10. the same mechanics on trained weights
if a.ckpt:
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = {k: v for k, v in ck["config"].items() if k != "streams"}
    cfg["mem_orders"] = tuple(cfg["mem_orders"]); cfg["head_halflife"] = tuple(cfg.get("head_halflife", ()))
    mt = Oll(STREAMS_REAL, **cfg); mt.load_state_dict(ck["model"]); mt.chunk = 8
    seg_checks(mt, "trained weights")
    inverse_check(mt, "trained weights")
    norm_check(mt, "trained weights")

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(R_, open(a.out, "w"), indent=1)
n_pass = sum(v["status"] == "PASS" for v in R_.values()); n_fail = sum(v["status"] == "FAIL" for v in R_.values())
print(f"\nSUMMARY {n_pass} PASS, {n_fail} FAIL, {len(R_) - n_pass - n_fail} NOT RUN")
