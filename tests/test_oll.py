"""Oll (the one model) against the reference implementation OneMachine, and its own state / erase contracts."""
import math
import numpy as np
import torch
from pfm.one import OneMachine, PHASE_PARAMS
from pfm.oll import Oll
from pfm.realworld import STREAMS_REAL, SID, RealData, make_batch

KW = dict(R=32, L=2, M=4, RM=128, mem_orders=(1, 4, 8, 12), copy_out=True, clock=True, seasonal=True, anticipate=True)


def live(m, scale=0.05, seed=0):
    """move every parameter off its birth value so that every path is exercised"""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * scale)
    return m


def pair(**kw):
    torch.manual_seed(0)
    ref = live(OneMachine(STREAMS_REAL, **{**KW, **kw}))
    new = Oll(STREAMS_REAL, chunk=16, **{**KW, **kw})
    new.load_state_dict(ref.state_dict())
    return ref, new


def rel(a, b):
    a, b = a.detach(), b.detach()
    a, b = (a.to(torch.complex128), b.to(torch.complex128)) if (a.is_complex() or b.is_complex()) else (a.double(), b.double())
    return float((a - b).abs().max() / (b.abs().max() + 1e-12))


_DATA = {}


def batch(domain, B=3, T=40, seed=0):
    if "d" not in _DATA:
        _DATA["d"] = RealData("val")
    return make_batch(_DATA["d"], np.random.default_rng(seed), B, T, [domain])


def loss_and_grads(m, b):
    h, ha = m.forward_all(b["x"], b["s"], b["dt"], b["q"], t_in=b["t_in"], t_out=b["t_out"])
    w, c = m.anticipation_nll(ha, b["s_out"], b["q"])
    l = m.nll(h, b["s_out"], b["y"]) + w + c
    loss = (l * b["mask"]).sum() / b["mask"].sum()
    m.zero_grad(); loss.backward()
    return h, l, {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


def test_equals_reference_values_and_gradients_every_domain():
    ref, new = pair()
    for dom in ("text", "weather", "grid", "market", "audio"):
        b = batch(dom)
        h0, l0, g0 = loss_and_grads(ref, b)
        h1, l1, g1 = loss_and_grads(new, b)
        assert rel(h1, h0) < 2e-4, (dom, rel(h1, h0))
        assert rel(l1, l0) < 2e-4, (dom, rel(l1, l0))
        gmax = max(float(v.abs().max()) for v in g0.values())
        for n in set(g0) | set(g1):  # a path skipped for this domain (e.g. the seasonal memory on text) has zero gradient
            g0.setdefault(n, torch.zeros(1)); g1.setdefault(n, torch.zeros_like(g0[n]))
        bad = {n: (rel(g1[n], g0[n]), float(g0[n].abs().max())) for n in g0 if float((g1[n] - g0[n]).abs().max()) > 2e-3 * max(float(g0[n].abs().max()), 1e-4 * gmax)}  # floor: gradients that are analytically zero (e.g. out_logscale on a softmax) are float noise
        assert not bad, (dom, bad)


def test_segments_and_events_equal_whole():
    for kw in (dict(), dict(mem_heads=3)):
        torch.manual_seed(1)
        m = live(Oll(STREAMS_REAL, chunk=8, **{**KW, **kw}), seed=1).eval()
        for dom in ("text", "weather", "market"):
            b = batch(dom, T=37, seed=3)
            f = lambda k, a, z: b[k][:, a:z]
            with torch.no_grad():
                h, ha, _ = m.forward_seq(b["x"], b["s"], b["dt"], b["q"], b["t_in"], b["t_out"])
                st, hs = None, []
                for a, z in ((0, 13), (13, 14), (14, 37)):
                    h_, _, st = m.forward_seq(f("x", a, z), f("s", a, z), f("dt", a, z), f("q", a, z), f("t_in", a, z), f("t_out", a, z), st)
                    hs.append(h_)
                assert rel(torch.cat(hs, 1), h) < 2e-4, (kw, dom, "segments", rel(torch.cat(hs, 1), h))
                st, hs = m.init_state(b["x"].shape[0]), []
                for t in range(37):
                    h_, st = m.step(b["x"][:, t], b["s"][:, t], b["dt"][:, t], b["q"][:, t], st, t_in=b["t_in"][:, t], t_out=b["t_out"][:, t])
                    hs.append(h_)
                assert rel(torch.stack(hs, 1), h) < 2e-4, (kw, dom, "events", rel(torch.stack(hs, 1), h))


def test_streaming_equals_reference_streaming():
    ref, new = pair()
    b = batch("weather", T=30, seed=5)
    with torch.no_grad():
        s0, s1, o0, o1 = ref.init_state(3), new.init_state(3), [], []
        for t in range(30):
            a = (b["x"][:, t], b["s"][:, t], b["dt"][:, t], b["q"][:, t])
            h0, s0 = ref.step(*a, s0, t_in=b["t_in"][:, t], t_out=b["t_out"][:, t]); o0.append(h0)
            h1, s1 = new.step(*a, s1, t_in=b["t_in"][:, t], t_out=b["t_out"][:, t]); o1.append(h1)
    assert rel(torch.stack(o1), torch.stack(o0)) < 2e-4


def test_erase_is_exact():
    torch.manual_seed(2)
    m = live(Oll(STREAMS_REAL, chunk=16, mem_heads=2, **KW), seed=2).eval()
    b = batch("text", B=2, T=60, seed=7)
    x, s, dt = b["x"], b["s"], b["dt"]
    nan = torch.full(x.shape, float("nan"), dtype=torch.float64)
    with torch.no_grad():
        _, _, stA = m.forward_seq(x[:, :20], s[:, :20], dt[:, :20], dt[:, :20], nan[:, :20], nan[:, :20])
        delta, _ = m.memory_delta(x[:, 20:35], s[:, 20:35], dt[:, 20:35], stA, nan[:, 20:35], nan[:, 20:35])
        _, _, stB = m.forward_seq(x[:, 20:35], s[:, 20:35], dt[:, 20:35], dt[:, 20:35], nan[:, 20:35], nan[:, 20:35], stA)
        _, _, stC = m.forward_seq(x[:, 35:], s[:, 35:], dt[:, 35:], dt[:, 35:], nan[:, 35:], nan[:, 35:], stB)
        erased = m.erase(stC, delta, float(dt[:, 35:].sum(1).max()))
        wg = torch.ones(x.shape); wg[:, 20:35] = 0.0  # the same stream with the middle segment never written
        _, _, never = m.forward_seq(x, s, dt, dt, nan, nan, None, wg)
    assert rel(erased["S"], never["S"]) < 1e-4 and rel(erased["Km"], never["Km"]) < 1e-4
    assert rel(stC["S"], never["S"]) > 1e-2  # the segment did write something


def test_adapter_removal_restores_base_exactly():
    torch.manual_seed(3)
    m = live(Oll(STREAMS_REAL, **KW), seed=3).eval()
    b = batch("grid", seed=9)
    base = m.phase_state()
    with torch.no_grad():
        h0 = m(b["x"], b["s"], b["dt"], b["q"], t_in=b["t_in"], t_out=b["t_out"])
        for p in m.phase_parameters():
            p.add_(0.1)
        h1 = m(b["x"], b["s"], b["dt"], b["q"], t_in=b["t_in"], t_out=b["t_out"])
        m.load_state_dict(base, strict=False)
        h2 = m(b["x"], b["s"], b["dt"], b["q"], t_in=b["t_in"], t_out=b["t_out"])
    assert rel(h1, h0) > 1e-3 and float((h2 - h0).abs().max()) == 0.0
    names = {n.split(".")[-1] for n, _ in m.named_parameters()} & set(PHASE_PARAMS)
    assert names == set(PHASE_PARAMS)


def test_output_distributions_are_normalised():
    torch.manual_seed(4)
    m = live(Oll(STREAMS_REAL, **KW), seed=4).eval()
    h = torch.randn(5, m.features(torch.zeros(1, 2 * m.R)).shape[-1] + 2 * m.R + 1)[:, :4 * m.R + 1]
    xs = torch.linspace(-1.5, 1.5, 20001, dtype=torch.float64)
    with torch.no_grad():
        for i, st in enumerate(STREAMS_REAL):
            if st.kind == "continuous":
                hh = h[:, None].expand(5, len(xs), h.shape[-1]).reshape(-1, h.shape[-1])
                l = m.nll(hh, torch.full((hh.shape[0],), i), xs.repeat(5)).view(5, -1)
                integ = torch.trapezoid(torch.exp(-l.double()), xs, dim=-1)
                assert float((integ - 1).abs().max()) < 1e-3, (st.name, integ)
            else:
                lp = m.symbol_logp(h, i)
                assert float((lp.exp().sum(-1) - 1).abs().max()) < 1e-4


def test_trunk_extensions_keep_every_contract():
    """own clock (selective), channel MLP, phase attention: segments == whole == events, the trunk still inverts,
    and gradients reach every new parameter"""
    import copy
    for kw in (dict(selective=True), dict(mlp=2), dict(attn_every=1), dict(selective=True, mlp=2, attn_every=2, mem_heads=2)):
        torch.manual_seed(5)
        m = live(Oll(STREAMS_REAL, chunk=8, **{**KW, **kw}), seed=5).eval()
        for dom in ("text", "weather"):
            b = batch(dom, T=29, seed=4)
            with torch.no_grad():
                h, _, _ = m.forward_seq(b["x"], b["s"], b["dt"], b["q"], b["t_in"], b["t_out"])
                st, hs = None, []
                for a0, z0 in ((0, 11), (11, 12), (12, 29)):
                    sl = lambda k: b[k][:, a0:z0]
                    h_, _, st = m.forward_seq(sl("x"), sl("s"), sl("dt"), sl("q"), sl("t_in"), sl("t_out"), st); hs.append(h_)
                assert rel(torch.cat(hs, 1), h) < 2e-4, (kw, dom, "segments", rel(torch.cat(hs, 1), h))
                st, hs = m.init_state(b["x"].shape[0]), []
                for t in range(29):
                    h_, st = m.step(b["x"][:, t], b["s"][:, t], b["dt"][:, t], b["q"][:, t], st, t_in=b["t_in"][:, t], t_out=b["t_out"][:, t]); hs.append(h_)
                assert rel(torch.stack(hs, 1), h) < 2e-4, (kw, dom, "events", rel(torch.stack(hs, 1), h))
        md = copy.deepcopy(m).double()
        b = batch("weather", T=33, seed=6)
        with torch.no_grad():
            e = md.embed(b["x"], b["s"], b["dt"]).double()
            hh = md.trunk_from(e, b["dt"].double(), b["q"].double())
            err = float((md.inverse(hh, b["dt"].double(), b["q"].double()) - e).norm() / e.norm())
        assert err < 1e-9, (kw, "inverse", err)
        m.train()
        b = batch("text", T=24, seed=8)
        _, l, g = loss_and_grads(m, b)
        new = [n for n, _ in m.named_parameters() if n.startswith(("selF", "selG", "mlpF", "mlpG", "attF"))]
        assert new and all(n in g and torch.isfinite(g[n]).all() for n in new), (kw, [n for n in new if n not in g])
