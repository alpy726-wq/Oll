"""Numerics check on the accelerator before any training: the JAX model on this device equals the PyTorch reference
(on CPU) for the chosen size, at the default (bf16 matmul passes on TPU) and the highest matmul precision, and its
gradients are finite. Prints PASS/FAIL. Run: python -m oll_jax.check --size m"""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import torch
from oll_jax import model as J
from oll_jax.convert import from_torch
from oll_jax.train_sizes import SIZES, build
from pfm.realworld import SID

ap = argparse.ArgumentParser()
ap.add_argument("--size", default="m")
ap.add_argument("--T", type=int, default=512)
ap.add_argument("--RM", type=int, default=4096)
a = ap.parse_args()
tm = build(a.size, RM=a.RM)
g = torch.Generator().manual_seed(1)
with torch.no_grad():
    for p in tm.parameters():
        p.add_(torch.randn(p.shape, generator=g) * 0.02)
tm.eval()
text = (b"Theorem. For every prime p, the field Z/pZ has p elements.\ndef add(a, b):\n    return a + b\n" * 40)[:a.T + 1]
xb = np.array([list(text[:-1])] * 2, dtype=np.int32); yb = np.array([list(text[1:])] * 2, dtype=np.int32)
x = torch.tensor(xb, dtype=torch.float64); s = torch.full(x.shape, SID["text"]); one = torch.ones(x.shape)
nan = torch.full(x.shape, float("nan"), dtype=torch.float64)
t0 = time.time()
with torch.no_grad():
    h, _, _ = tm.forward_seq(x, s, one, one, nan, nan, None, None, False)
    ref = tm.nll(h, s, torch.tensor(yb, dtype=torch.float64)).numpy()
print(f"reference (PyTorch, CPU) {time.time() - t0:.1f}s, mean nll {ref.mean():.4f}", flush=True)
c, cfg = J.constants(tm), J.config_of(tm)
p = {k: jnp.asarray(v) for k, v in from_torch(tm).items()}
ok_all = True
for prec, tol in (("highest", 1e-3), ("default", 2e-2)):
    with jax.default_matmul_precision(prec):
        f = jax.jit(lambda q, xx, yy: J.nll(q, c, cfg, xx, yy))
        lj = np.asarray(f(p, jnp.asarray(xb), jnp.asarray(yb)))
    d = float(np.abs(lj - ref).max() / np.abs(ref).max()); dm = abs(float(lj.mean()) - float(ref.mean())) / abs(float(ref.mean()))
    ok = d < tol
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} {jax.devices()[0].device_kind} precision={prec}: max rel dev {d:.2e} (mean {dm:.2e}), tolerance {tol}", flush=True)
gfun = jax.jit(jax.grad(lambda q: J.nll(q, c, cfg, jnp.asarray(xb), jnp.asarray(yb)).mean()))
gr = gfun(p)
fin = all(bool(jnp.isfinite(v).all()) for v in gr.values())
ok_all &= fin
print(f"{'PASS' if fin else 'FAIL'} gradients finite for all {len(gr)} parameter tensors", flush=True)
print("ALL PASS" if ok_all else "SOME CHECK FAILED", flush=True)
