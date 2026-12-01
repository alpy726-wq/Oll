"""Oll in JAX, for TPUs (Kaggle v5e-8 / v3-8). The text path of pfm/oll.py, the same mathematics with the same
parameter names, so weights move between the two (oll_jax/convert.py) and tests/test_oll_jax.py checks equality.

Text events (bytes, dt = 1, no clock) are what the TPU pretrains on; the trained weights then live in pfm/life.py.
Static shapes only (no host syncs, no data-dependent branches), float32/complex64 inside.
Constants (prime codes, role phases, context permutations, readout codes) are computed once in float64 on the host."""
import math
import numpy as np
import jax
import jax.numpy as jnp


def rms(x):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)


# ---------------------------------------------------------------------------------------------- constants
def constants(tm):
    """everything fixed, from a pfm.oll.Oll instance `tm` (float64 on the host), as numpy arrays"""
    import torch
    from pfm.realworld import SID
    TXT = SID["text"]
    g = lambda t: t.detach().cpu().numpy()
    R, RM = tm.R, tm.RM
    b = np.arange(256, dtype=np.float64)
    f, fm = g(tm.f), g(tm.fm)
    ph = 2 * np.pi * np.modf(b[:, None] * f / tm.streams[TXT].scale)[0] + g(tm.psi)[TXT][None]
    half = RM // 2
    fine = 2 * np.pi * np.modf(b[:, None] * fm[half:] / tm.streams[TXT].scale)[0]
    c = dict(
        TXT=TXT, R=R, RM=RM, half=half,
        A=g(tm.A).astype(np.float32), Amean=float(g(tm.A).mean()),
        code_ph=np.mod(ph, 2 * np.pi).astype(np.float32),                     # (256, R) phase of every byte, role bound
        coarse_g=(b[:, None] * (fm[:half] / fm[half - 1]) * 4.0).astype(np.float32),  # (256, half) x g_k * 4 (width divides)
        fine_psim=np.mod(fine + g(tm.psim)[TXT][None, half:], 2 * np.pi).astype(np.float32),  # (256, half)
        psim_coarse=g(tm.psim)[TXT][:half].astype(np.float32),
        ctx_perm=g(tm.ctx_perm).astype(np.int32),
        E=g(getattr(tm, f"E{TXT}")),                                           # (R, 256) complex64 readout codes
        unbind=g(tm.unbind)[TXT],                                              # (R,) complex64
        U={k: g(v) for k, v in tm.state_dict().items() if k.endswith(".W.U")},
        M=int(tm.F[0].conv.c_re.shape[1]),
    )
    return c


def config_of(tm):
    return dict(R=tm.R, L=tm.L, RM=tm.RM, orders=list(tm.mem_orders), H=tm.H, copy_out=tm.copy_out, anchor=tm.anchor,
                mlp=tm.mlp, attn_blocks=list(tm.attn_blocks), slow_in_trunk=tm.slow_in_trunk, attn_heads=(tm.attF[0].H if tm.attn_blocks else 0), chunk=tm.chunk)


# ---------------------------------------------------------------------------------------------- pieces
def context_keys(P, orders, perm, dist=None):
    """P (B,T,RM) phases; order-n key = sum_{i<n} perm_i(P_{t-i}) (events before the window: 0); with dist (B,T) the
    term i enters only where i <= dist (anchored at the last line break)"""
    out, acc, done, T = {}, P, 1, P.shape[1]
    for n in sorted(set(orders)):
        for i in range(done, n):
            if i < T:
                term = jnp.pad(jnp.take(P[:, :-i], perm[i], axis=-1), ((0, 0), (i, 0), (0, 0)))
                if dist is not None:
                    term = term * (dist >= i)[..., None]
                acc = acc + term
        done = max(done, n)
        out[n] = acc
    return out


def ct_kernel(p, pre, T, d0=1.0, q0=1.0):
    lam = jnp.exp(jnp.minimum(p[pre + "log_lam"], math.log(4.0)))
    a = -lam + 1j * p[pre + "omega"]                                           # (C,M)
    cc = p[pre + "c_re"] + 1j * p[pre + "c_im"]
    t = jnp.arange(T, dtype=jnp.float32)
    k = (cc * jnp.exp(q0 * a))[:, None, :] * jnp.exp(a[:, None, :] * (d0 * t)[None, :, None])
    return jnp.real(k.sum(-1))                                                 # (C,T)


def causal_conv(u, k):
    """u (B,T,C), k (C,T): y_t = sum_j k_j u_{t-j}, by FFT (same as pfm.model.fft_causal_conv)"""
    T = u.shape[1]
    n = 1 << math.ceil(math.log2(2 * T))
    U = jnp.fft.rfft(jnp.swapaxes(u, 1, 2), n=n)
    K = jnp.fft.rfft(k, n=n)
    return jnp.swapaxes(jnp.fft.irfft(U * K, n=n)[..., :T], 1, 2)


def to_c(u):
    """real channels (2k, 2k+1) -> complex (view_as_complex of reshape(..., -1, 2))"""
    v = u.reshape(*u.shape[:-1], -1, 2)
    return v[..., 0] + 1j * v[..., 1]


def to_r(z):
    return jnp.stack([jnp.real(z), jnp.imag(z)], -1).reshape(*z.shape[:-1], -1)


def phase_filter(p, pre, u):
    z = to_c(u)
    z = jnp.fft.ifft(jnp.fft.fft(z, norm="ortho") * jnp.exp(1j * p[pre + "theta"]), norm="ortho")
    return to_r(z)


def kuramoto(p, pre, u):
    z = to_c(u)
    ph = z / (jnp.abs(z) + 1e-6)
    Ku = (ph @ p[pre + "kq"].astype(ph.dtype)) @ p[pre + "kp"].T.astype(ph.dtype)
    dphi = jnp.imag(jnp.conj(ph) * Ku)
    return to_r(z * jnp.exp(1j * dphi))


def spectral(p, c, pre, u):
    return ((u @ p[pre + "V"]) * jnp.exp(p[pre + "sigma"])) @ c["U"][pre + "U"].T


def phase_attention(p, pre, n, heads):
    B, T, C = n.shape
    dk = p[pre + "wq"].shape[1] // heads
    dv = C // heads

    def phi(th):
        th = th.reshape(B, T, heads, dk)
        return jnp.swapaxes(jnp.concatenate([jnp.cos(th), jnp.sin(th)], -1), 1, 2) / math.sqrt(dk)
    fq, fk = phi(n @ p[pre + "wq"]), phi(n @ p[pre + "wk"])
    v = jnp.swapaxes((n @ p[pre + "wv"]).reshape(B, T, heads, dv), 1, 2)
    mu = jnp.exp(p[pre + "logmu"])
    t = jnp.arange(T, dtype=jnp.float32)
    gap = t[:, None] - t[None, :]
    D = jnp.exp(-mu[:, None, None] * jnp.maximum(gap, 0)[None]) * (gap >= 0)[None]   # (H,T,T), current event included
    o = ((fq @ jnp.swapaxes(fk, -1, -2)) * D[None]) @ v
    o = o * jax.lax.rsqrt(jnp.mean(o * o, -1, keepdims=True) + 1e-6)
    return jnp.swapaxes(o, 1, 2).reshape(B, T, C) @ p[pre + "wo"]


def branch(p, c, cfg, kind, i, x):
    pre = f"{kind}.{i}."
    n = rms(x)
    T = x.shape[1]
    y = causal_conv(n, ct_kernel(p, pre + "conv.", T))
    out = p[pre + "alpha"] * spectral(p, c, pre + "W.", kuramoto(p, pre + "sync.", phase_filter(p, pre + "phase.", y)) * jax.nn.silu(n))
    if cfg["mlp"]:
        m = f"mlp{kind}.{i}."
        out = out + (jax.nn.silu(n @ p[m + "m1.weight"].T + p[m + "m1.bias"]) @ p[m + "m2.weight"].T + p[m + "m2.bias"])
    if kind == "F" and i in cfg["attn_blocks"]:
        out = out + phase_attention(p, f"attF.{cfg['attn_blocks'].index(i)}.", n, cfg["attn_heads"])
    return out


def read_weights(p, cfg):
    no = len(cfg["orders"])
    ow = (jnp.exp(p["mem_order_logw"]) / no) if no > 1 else jnp.ones(1)
    Wr = ow[:, None]
    Wc = p["copy_gain"][:, None] if cfg["copy_out"] else None
    if cfg["H"] > 1:
        Wr = jnp.concatenate([Wr, jnp.exp(p["mem_slow_logw"]) * (1.0 if cfg.get("slow_in_trunk", True) else 0.0)], 1)
        if cfg["copy_out"]:
            Wc = jnp.concatenate([Wc, p["copy_gain_slow"]], 1)
    return Wr, Wc


def head_mu(p, cfg):
    mu0 = jnp.exp(p["mem_logmu"])[None]
    return mu0 if cfg["H"] == 1 else jnp.concatenate([mu0, jnp.exp(p["mem_logmu_extra"])])


# ---------------------------------------------------------------------------------------------- the model on text
def forward(p, c, cfg, xb):
    """xb (B,T) int32 bytes -> features h (B,T,D) (D = 2R, or 4R+1 with the copy read-out). A fresh state per window."""
    B, T = xb.shape
    R, RM, TXT = c["R"], c["RM"], c["TXT"]
    ph = jnp.asarray(c["code_ph"])[xb]                                         # (B,T,R)
    A = jnp.asarray(c["A"])
    code = jnp.concatenate([A * jnp.cos(ph), A * jnp.sin(ph)], -1)
    # --- context-keyed phase memory
    width = jnp.exp(p["mem_logwidth"][TXT])
    coarse = jnp.mod(2 * math.pi * jnp.asarray(c["coarse_g"])[xb] / width + jnp.asarray(c["psim_coarse"]), 2 * math.pi)
    P = jnp.concatenate([coarse, jnp.asarray(c["fine_psim"])[xb]], -1)          # (B,T,RM)
    dist = None
    if cfg["anchor"]:
        idx = jnp.arange(T, dtype=jnp.float32)[None]
        last_b = jax.lax.cummax(jnp.where(xb == 10, idx, -1e12), axis=1)
        dist = jnp.where(last_b >= 0, idx - last_b, 1e9)
    CK = context_keys(P, cfg["orders"], jnp.asarray(c["ctx_perm"]), dist)
    v = jnp.exp(1j * ph).astype(jnp.complex64)
    mu = head_mu(p, cfg)
    Wr, Wc = read_weights(p, cfg)
    t = jnp.arange(T, dtype=jnp.float32)
    gap = t[:, None] - t[None, :]
    D = jnp.exp(-mu[:, None, None] * jnp.maximum(gap, 0)[None]) * (gap > 0)[None]   # (H,T,T) strictly earlier events
    r, rc, kms = 0, 0, []
    for o, n in enumerate(cfg["orders"]):
        k = jnp.exp(1j * jnp.mod(CK[n], 2 * math.pi)).astype(jnp.complex64)
        w = jnp.pad(k[:, :-1], ((0, 0), (1, 0), (0, 0)))                         # write key of event j = key before j
        sim = (k @ jnp.conj(jnp.swapaxes(w, 1, 2))) / RM                        # (B,T,T)
        Ah = sim[:, None] * D[None]                                             # (B,H,T,T)
        ro = Ah @ v[:, None]                                                    # (B,H,T,R)
        r = r + (ro * Wr[o][None, :, None, None]).sum(1)
        if cfg["copy_out"]:
            rc = rc + (ro * Wc[o][None, :, None, None]).sum(1)
            kms.append(jnp.swapaxes(jnp.abs(Ah.sum(-1)), 1, 2))               # (B,T,H)
    e = code + p["mem_beta"][TXT] * jnp.concatenate([jnp.real(r), jnp.imag(r)], -1) * c["Amean"]
    # --- trunk
    x1, x2 = e[..., :R], e[..., R:]
    for i in range(cfg["L"]):
        x1 = x1 + branch(p, c, cfg, "F", i, x2)
        x2 = x2 + branch(p, c, cfg, "G", i, x1)
        a, b_, cc_, d = [p[f"P.{i}.pl"][:, j] for j in range(4)]
        x1, x2 = a * x1 + b_ * x2, cc_ * x1 + d * x2
    h = rms(jnp.concatenate([x1, x2], -1)) * p["gain"]
    if cfg["copy_out"]:
        km = jnp.concatenate(kms, -1)
        g = p["gate_b"] + (km * p["gate_km"]).sum(-1, keepdims=True) + h @ p["gate_h.weight"].T + p["gate_h.bias"]
        h = jnp.concatenate([h, jnp.real(rc), jnp.imag(rc), g], -1)
    return h


def log_probs(p, c, cfg, h):
    """(B,T,256) log-probabilities of the next byte"""
    R, TXT = c["R"], c["TXT"]
    E, ub = jnp.asarray(c["E"]), jnp.asarray(c["unbind"])

    def logits(hh):
        z = (hh[..., :R] + 1j * hh[..., R:2 * R]) * jnp.exp(p["out_logscale"]) * ub
        s = z.astype(jnp.complex64) @ E
        return jnp.log(jnp.real(s) ** 2 + jnp.imag(s) ** 2 + 1e-9)
    lt = jax.nn.log_softmax(logits(h) * jnp.exp(p["sym_logtemp"][TXT]), -1)
    if not cfg["copy_out"]:
        return lt
    lc = jax.nn.log_softmax(logits(h[..., 2 * R:4 * R]) * jnp.exp(p["copy_logtemp"]), -1)
    lam = jax.nn.sigmoid(h[..., 4 * R])[..., None]
    return jnp.logaddexp(jnp.log1p(-lam + 1e-6) + lt, jnp.log(lam + 1e-6) + lc)


def nll(p, c, cfg, xb, yb):
    lp = log_probs(p, c, cfg, forward(p, c, cfg, xb))
    return -jnp.take_along_axis(lp, yb[..., None], -1)[..., 0]


# ---------------------------------------------------------------------------------------------- with a carried state
def init_state(c, cfg, B):
    """the constant-size state of a fresh life (text): memory, familiarity, context history, oscillators, attention"""
    no, H, RM, R = len(cfg["orders"]), cfg["H"], c["RM"], c["R"]
    M = c.get("M", 8)
    z = lambda *s: jnp.zeros(s, jnp.complex64)
    st = dict(S=z(no, B, H, RM, R), Km=z(no, B, H, RM), klast=z(no, B, RM),
              hist=jnp.zeros((B, max(cfg["orders"]) - 1, RM), jnp.float32), since_b=jnp.full((B,), 1e9, jnp.float32),
              conv=[z(B, R, M) for _ in range(2 * cfg["L"])],
              attn=[jnp.zeros((B, cfg["attn_heads"], 2 * (R // 2 // cfg["attn_heads"]), R // cfg["attn_heads"]), jnp.float32)
                    for _ in cfg["attn_blocks"]])
    return st


def _conv_state(p, pre, u, s0, d0=1.0, q0=1.0):
    """regular clock: y = conv(u) + contribution of the initial state; final state"""
    lam = jnp.exp(jnp.minimum(p[pre + "log_lam"], math.log(4.0)))
    a = (-lam + 1j * p[pre + "omega"]).astype(jnp.complex64)
    cc = (p[pre + "c_re"] + 1j * p[pre + "c_im"]).astype(jnp.complex64)
    T = u.shape[1]
    t = jnp.arange(T, dtype=jnp.float32)
    y = causal_conv(u, ct_kernel(p, pre, T, d0, q0))
    E1 = jnp.exp(a[None] * (d0 * (t + 1))[:, None, None])                        # (T,C,M)
    y = y + jnp.real(jnp.einsum("bcm,tcm->btc", s0, (cc * jnp.exp(q0 * a))[None] * E1))
    Ej = jnp.exp(a[None] * (d0 * (T - 1 - t))[:, None, None])
    sT = jnp.einsum("btc,tcm->bcm", u.astype(jnp.complex64), Ej) + jnp.exp(a * d0 * T)[None] * s0
    return y, sT


def _attn_state(p, pre, n, heads, S0):
    B, T, C = n.shape
    dk = p[pre + "wq"].shape[1] // heads
    dv = C // heads

    def phi(th):
        th = th.reshape(B, T, heads, dk)
        return jnp.swapaxes(jnp.concatenate([jnp.cos(th), jnp.sin(th)], -1), 1, 2) / math.sqrt(dk)
    fq, fk = phi(n @ p[pre + "wq"]), phi(n @ p[pre + "wk"])
    v = jnp.swapaxes((n @ p[pre + "wv"]).reshape(B, T, heads, dv), 1, 2)
    mu = jnp.exp(p[pre + "logmu"])
    t = jnp.arange(T, dtype=jnp.float32)
    gap = t[:, None] - t[None, :]
    D = jnp.exp(-mu[:, None, None] * jnp.maximum(gap, 0)[None]) * (gap >= 0)[None]
    o = ((fq @ jnp.swapaxes(fk, -1, -2)) * D[None]) @ v
    o = o + jnp.exp(-mu[None, :, None] * (t + 1)[None, None])[..., None] * (fq @ S0)
    w = jnp.exp(-mu[None, :, None] * (T - 1 - t)[None, None])
    S = jnp.exp(-mu * T)[None, :, None, None] * S0 + jnp.swapaxes(fk * w[..., None], -1, -2) @ v
    o = o * jax.lax.rsqrt(jnp.mean(o * o, -1, keepdims=True) + 1e-6)
    return jnp.swapaxes(o, 1, 2).reshape(B, T, C) @ p[pre + "wo"], S


def forward_state(p, c, cfg, xb, st):
    """as forward(), continuing from the state st (one segment); returns features and the state after it.
    Equal to pfm.oll.Oll.forward_seq on text with a carried state (tests/test_oll_jax.py)."""
    B, T = xb.shape
    R, RM, TXT = c["R"], c["RM"], c["TXT"]
    ph = jnp.asarray(c["code_ph"])[xb]
    A = jnp.asarray(c["A"])
    code = jnp.concatenate([A * jnp.cos(ph), A * jnp.sin(ph)], -1)
    width = jnp.exp(p["mem_logwidth"][TXT])
    coarse = jnp.mod(2 * math.pi * jnp.asarray(c["coarse_g"])[xb] / width + jnp.asarray(c["psim_coarse"]), 2 * math.pi)
    P = jnp.concatenate([coarse, jnp.asarray(c["fine_psim"])[xb]], -1)
    nh = st["hist"].shape[1]
    Pf = jnp.concatenate([st["hist"], P], 1)
    dist, since = None, st["since_b"]
    if cfg["anchor"]:
        idx = jnp.arange(T, dtype=jnp.float32)[None]
        last_b = jax.lax.cummax(jnp.where(xb == 10, idx, -1e12), axis=1)
        d = jnp.where(last_b >= 0, idx - last_b, idx + 1 + since[:, None])
        dist = jnp.concatenate([jnp.full((B, nh), 1e9), d], 1)
        since = d[:, -1]
    CK = context_keys(Pf, cfg["orders"], jnp.asarray(c["ctx_perm"]), dist)
    v = jnp.exp(1j * ph).astype(jnp.complex64)
    mu = head_mu(p, cfg)
    Wr, Wc = read_weights(p, cfg)
    t = jnp.arange(T, dtype=jnp.float32)
    gap = t[:, None] - t[None, :]
    D = jnp.exp(-mu[:, None, None] * jnp.maximum(gap, 0)[None]) * (gap > 0)[None]
    din = jnp.exp(-mu[:, None] * (t + 1)[None])                                   # (H,T) decay from the state
    wj = jnp.exp(-mu[:, None] * (T - 1 - t)[None])                                # (H,T) decay to the segment end
    dT = jnp.exp(-mu * T)
    r, rc, kms, S_new, K_new, kl_new = 0, 0, [], [], [], []
    for o, n in enumerate(cfg["orders"]):
        k = jnp.exp(1j * jnp.mod(CK[n][:, nh:], 2 * math.pi)).astype(jnp.complex64)
        w = jnp.concatenate([st["klast"][o][:, None], k[:, :-1]], 1)
        sim = (k @ jnp.conj(jnp.swapaxes(w, 1, 2))) / RM
        Ah = sim[:, None] * D[None]
        ro = Ah @ v[:, None] + (k[:, None] @ st["S"][o]) / RM * din[None, :, :, None]
        r = r + (ro * Wr[o][None, :, None, None]).sum(1)
        if cfg["copy_out"]:
            rc = rc + (ro * Wc[o][None, :, None, None]).sum(1)
            fam = Ah.sum(-1) + jnp.einsum("btm,bhm->bht", k, st["Km"][o]) / RM * din[None]
            kms.append(jnp.swapaxes(jnp.abs(fam), 1, 2))
        S_new.append(dT[None, :, None, None] * st["S"][o] + (jnp.swapaxes(jnp.conj(w), 1, 2)[:, None] * wj[None, :, None, :]) @ v[:, None])
        K_new.append(dT[None, :, None] * st["Km"][o] + jnp.einsum("bjm,hj->bhm", jnp.conj(w), wj.astype(jnp.complex64)))
        kl_new.append(k[:, -1])
    e = code + p["mem_beta"][TXT] * jnp.concatenate([jnp.real(r), jnp.imag(r)], -1) * c["Amean"]
    x1, x2 = e[..., :R], e[..., R:]
    convs, atts = [], []
    for i in range(cfg["L"]):
        for kind in ("F", "G"):
            pre = f"{kind}.{i}."
            xin = x2 if kind == "F" else x1
            n_ = rms(xin)
            y, s1 = _conv_state(p, pre + "conv.", n_, st["conv"][2 * i + (kind == "G")])
            out = p[pre + "alpha"] * spectral(p, c, pre + "W.", kuramoto(p, pre + "sync.", phase_filter(p, pre + "phase.", y)) * jax.nn.silu(n_))
            if cfg["mlp"]:
                m = f"mlp{kind}.{i}."
                out = out + (jax.nn.silu(n_ @ p[m + "m1.weight"].T + p[m + "m1.bias"]) @ p[m + "m2.weight"].T + p[m + "m2.bias"])
            if kind == "F" and i in cfg["attn_blocks"]:
                j = cfg["attn_blocks"].index(i)
                oa, sa = _attn_state(p, f"attF.{j}.", n_, cfg["attn_heads"], st["attn"][j])
                out = out + oa; atts.append(sa)
            convs.append(s1)
            if kind == "F":
                x1 = x1 + out
            else:
                x2 = x2 + out
        a_, b_, cc_, d_ = [p[f"P.{i}.pl"][:, j] for j in range(4)]
        x1, x2 = a_ * x1 + b_ * x2, cc_ * x1 + d_ * x2
    h = rms(jnp.concatenate([x1, x2], -1)) * p["gain"]
    if cfg["copy_out"]:
        km = jnp.concatenate(kms, -1)
        g = p["gate_b"] + (km * p["gate_km"]).sum(-1, keepdims=True) + h @ p["gate_h.weight"].T + p["gate_h.bias"]
        h = jnp.concatenate([h, jnp.real(rc), jnp.imag(rc), g], -1)
    new = dict(S=jnp.stack(S_new), Km=jnp.stack(K_new), klast=jnp.stack(kl_new), hist=Pf[:, -nh:], since_b=since, conv=convs, attn=atts)
    return h, new


def nll_state(p, c, cfg, xb, yb, st):
    h, new = forward_state(p, c, cfg, xb, st)
    return -jnp.take_along_axis(log_probs(p, c, cfg, h), yb[..., None], -1)[..., 0], new
