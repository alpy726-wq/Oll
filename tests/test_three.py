import math, numpy as np, torch
from pfm.one import OneMachine
from pfm.three import LivingMachine
from pfm.realworld import STREAMS_REAL, SID

KW = dict(R=32, L=2, M=4, RM=128, mem_orders=(1, 4, 8, 12), copy_out=True, clock=True, seasonal=True, anticipate=True)


def text(B=2, T=40, seed=0):
    g = np.random.default_rng(seed)
    x = torch.tensor(g.integers(32, 120, (B, T)).astype(np.float64))
    s = torch.full((B, T), SID["text"]); one = torch.ones(B, T); nan = torch.full((B, T), float("nan"), dtype=torch.float64)
    return x, s, one, nan


def rel(a, b):
    return float((a - b).detach().abs().max() / (b.detach().abs().max() + 1e-9))


def test_v3_defaults_equal_v2():
    torch.manual_seed(0)
    old = OneMachine(STREAMS_REAL, **KW)
    with torch.no_grad():  # zero-born parameters off zero so that every path is compared
        for p in old.parameters():
            if p.abs().max() == 0:
                p.normal_(0, 0.05)
    new = LivingMachine(STREAMS_REAL, chunk=16, **KW)
    new.load_state_dict(old.state_dict())
    x, s, one, nan = text()
    h0, a0 = old.forward_all(x, s, one, one, t_in=nan, t_out=nan)
    h1, a1 = new.forward_all(x, s, one, one, t_in=nan, t_out=nan)
    assert rel(h1, h0) < 1e-4 and rel(a1, a0) < 1e-4


def test_v3_irregular_clock_equal_v2():
    torch.manual_seed(0)
    old = OneMachine(STREAMS_REAL, **KW); new = LivingMachine(STREAMS_REAL, chunk=16, **KW); new.load_state_dict(old.state_dict())
    x, s, one, nan = text()
    dt = torch.rand(x.shape) * 2
    h0, _ = old.forward_all(x, s, dt, dt, t_in=nan, t_out=nan)
    h1, _ = new.forward_all(x, s, dt, dt, t_in=nan, t_out=nan)
    assert rel(h1, h0) < 1e-4


def test_v3_segments_equal_whole_and_streaming():
    for flags in (dict(), dict(mem_heads=4, selective=True, mlp=2)):
        torch.manual_seed(1)
        m = LivingMachine(STREAMS_REAL, chunk=8, **flags, **KW)
        with torch.no_grad():  # move every zero-born parameter off zero so that all paths matter
            for n_, p in m.named_parameters():
                if p.abs().max() == 0:
                    p.normal_(0, 0.05)
        x, s, one, nan = text(T=37)
        h, ha, _ = m.forward_seq(x, s, one, one, nan, nan)
        st, hs = None, []
        for a, b in ((0, 13), (13, 14), (14, 37)):
            h_, _, st = m.forward_seq(x[:, a:b], s[:, a:b], one[:, a:b], one[:, a:b], nan[:, a:b], nan[:, a:b], st)
            hs.append(h_)
        assert rel(torch.cat(hs, 1), h) < 1e-4, flags
        st, hs = None, []
        for t in range(37):
            h_, _, st = m.forward_seq(x[:, t:t + 1], s[:, t:t + 1], one[:, t:t + 1], one[:, t:t + 1], nan[:, t:t + 1], nan[:, t:t + 1], st)
            hs.append(h_)
        assert rel(torch.cat(hs, 1), h) < 1e-4, flags
