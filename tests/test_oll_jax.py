"""The JAX (TPU) version gives the same outputs as pfm.oll.Oll with the same weights, on text."""
import numpy as np
import pytest
import torch
jax = pytest.importorskip("jax")
import jax.numpy as jnp
from pfm.oll import Oll
from pfm.realworld import STREAMS_REAL, SID
from oll_jax import model as J
from oll_jax.convert import from_torch

TEXT = b"\nFrance:Paris\nItaly:Rome\nThe river rose in spring, and the town by the river was quiet. Paris is large.\n"


@pytest.mark.parametrize("kw", [dict(), dict(mem_heads=2, mlp=1, attn_every=1, anchor=True, mem_orders=(1, 4, 8, 12, 16))])
def test_jax_equals_torch(kw):
    torch.manual_seed(0)
    base = dict(R=32, L=2, M=4, RM=128, copy_out=True, clock=True, seasonal=True, anticipate=True)
    tm = Oll(STREAMS_REAL, **{**base, **kw})
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    tm.eval()
    x = torch.tensor([list(TEXT[:-1]), list(TEXT[1:])], dtype=torch.float64)
    y = torch.tensor([list(TEXT[1:]) + [10]], dtype=torch.long).repeat(2, 1)[:, :x.shape[1]]
    s = torch.full(x.shape, SID["text"]); one = torch.ones(x.shape); nan = torch.full(x.shape, float("nan"), dtype=torch.float64)
    with torch.no_grad():
        h, _, _ = tm.forward_seq(x, s, one, one, nan, nan)
        l = tm.nll(h, s, y.double())
    c, cfg, p = J.constants(tm), J.config_of(tm), {k: jnp.asarray(v) for k, v in from_torch(tm).items()}
    xb = jnp.asarray(x.numpy().astype(np.int32))
    hj = np.asarray(J.forward(p, c, cfg, xb))
    lj = np.asarray(J.nll(p, c, cfg, xb, jnp.asarray(y.numpy().astype(np.int32))))
    dh = np.abs(hj - h.numpy()).max() / np.abs(h.numpy()).max()
    dl = np.abs(lj - l.numpy()).max() / np.abs(l.numpy()).max()
    assert dh < 2e-3 and dl < 2e-3, (dh, dl)


def test_jax_gradients_equal_torch():
    torch.manual_seed(0)
    tm = Oll(STREAMS_REAL, R=32, L=2, M=4, RM=128, mem_heads=2, mlp=1, attn_every=1, anchor=True, mem_orders=(1, 4, 8, 12, 16))
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    xb = np.array([list(TEXT[:-1])], dtype=np.int32); yb = np.array([list(TEXT[1:])], dtype=np.int32)
    x = torch.tensor(xb, dtype=torch.float64); s = torch.full(x.shape, SID["text"]); one = torch.ones(x.shape)
    nan = torch.full(x.shape, float("nan"), dtype=torch.float64)
    h, _, _ = tm.forward_seq(x, s, one, one, nan, nan, None, None, False)
    loss = tm.nll(h, s, torch.tensor(yb, dtype=torch.float64))[:, 8:].mean()
    tm.zero_grad(); loss.backward()
    gt = {n: p.grad.numpy() for n, p in tm.named_parameters() if p.grad is not None}
    c, cfg = J.constants(tm), J.config_of(tm)
    p = {k: jnp.asarray(v) for k, v in from_torch(tm).items()}
    lj, gj = jax.value_and_grad(lambda q: J.nll(q, c, cfg, jnp.asarray(xb), jnp.asarray(yb))[:, 8:].mean())(p)
    assert abs(float(lj) - float(loss)) < 1e-3 * abs(float(loss))
    gmax = max(np.abs(v).max() for v in gt.values())
    bad = {n: float(np.abs(np.asarray(gj[n]) - gt[n]).max()) for n in gt
           if np.abs(np.asarray(gj[n]) - gt[n]).max() > 1e-2 * max(np.abs(gt[n]).max(), 1e-3 * gmax)}
    assert not bad, bad


def test_jax_carried_state_equals_torch_segments():
    torch.manual_seed(0)
    tm = Oll(STREAMS_REAL, R=32, L=2, M=4, RM=128, mem_heads=2, mlp=1, attn_every=1, anchor=True, mem_orders=(1, 4, 8, 12, 16), chunk=64)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    tm.eval()
    xb = np.array([list(TEXT[:-1]), list(TEXT[1:])], dtype=np.int32)
    c, cfg = J.constants(tm), J.config_of(tm)
    p = {k: jnp.asarray(v) for k, v in from_torch(tm).items()}
    st, hs_t, hs_j = None, [], []
    stj = J.init_state(c, cfg, 2)
    for a0, z0 in ((0, 17), (17, 18), (18, xb.shape[1])):
        x = torch.tensor(xb[:, a0:z0], dtype=torch.float64); s = torch.full(x.shape, SID["text"]); one = torch.ones(x.shape)
        nan = torch.full(x.shape, float("nan"), dtype=torch.float64)
        with torch.no_grad():
            h, _, st = tm.forward_seq(x, s, one, one, nan, nan, st)
        hs_t.append(h.numpy())
        hj, stj = J.forward_state(p, c, cfg, jnp.asarray(xb[:, a0:z0]), stj)
        hs_j.append(np.asarray(hj))
    ht, hj = np.concatenate(hs_t, 1), np.concatenate(hs_j, 1)
    d = np.abs(hj - ht).max() / np.abs(ht).max()
    assert d < 2e-3, d
    whole = np.asarray(J.forward(p, c, cfg, jnp.asarray(xb)))
    assert np.abs(whole - hj).max() / np.abs(whole).max() < 2e-3
