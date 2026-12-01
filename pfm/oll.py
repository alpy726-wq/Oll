"""Oll: the one model. Every component of the paper's machine and of the frozen architecture (runs/ablate) in one
class, with an explicit state so that the same code trains on segments, carries its state across them, and lives on a
stream one event at a time; written for GPUs (no float64 in the heavy paths, few host syncs).

What is in it (OneMachine is the reference implementation; tests/test_oll.py checks equality, values and gradients):
  input     parameter-free prime-frequency code of every value, typed streams bound to frozen role phases (Sec. 2)
  trunk     reversible continuous-time oscillator blocks (CTConv + phase filter + Kuramoto + spectral W + PhaseLinear)
  memory    associative phase memory with context keys of orders 1,4,8,12: one-pass write, exact erase (Prop. 1)
  output    phase-amplitude density with closed-form normaliser (continuous), softmax over candidates (discrete),
            gated copy read-out from the memory
  time      calendar clock, seasonal (time-of-day / week) memory, anticipation of when and which stream comes next
  adapters  the phase parameters (theta, sigma, alpha, Kuramoto, PhaseLinear) as a removable adapter (Sec. 5.6)
  state     forward_seq(..., state) -> features, new state: segment-by-segment == whole == one event at a time

Optional (off by default, reproduces OneMachine exactly when off):
  mem_heads > 1: extra memory timescales (each head a full copy of the read with its own decay and weight)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .one import OneMachine, OneBranch, unit32, PHASE_PARAMS
from .model import rms, fft_causal_conv
from .continuous import DT_MAX


# ---------------------------------------------------------------------------------------------- oscillator trunk
def _scan2(u, dt, a, s0):
    """s_t = e^{a dt_t} s_{t-1} + u_t, complex64, two-level: sequential inside chunks of ~sqrt(T) events (vectorised
    over chunks), then chunk states carried across chunks; every factor has |e^{a dt}| <= 1, so nothing grows.
    u (B,T,C) real, dt (B,T), a (C,M), s0 (B,C,M) or None -> s (B,T,C,M) complex64"""
    B, T, C = u.shape
    M = a.shape[1]
    per_ch = dt.dim() == 3                                                # (B,T,C): every channel has its own clock
    Lc = max(1, int(math.ceil(math.sqrt(T))))
    nC = (T + Lc - 1) // Lc
    pad = nC * Lc - T
    if pad:
        u = Fn.pad(u, (0, 0, 0, pad)); dt = Fn.pad(dt, (0, 0, 0, pad) if per_ch else (0, pad))
    uc = u.view(B, nC, Lc, C).to(torch.complex64)
    dc = dt.view(B, nC, Lc, C).float() if per_ch else dt.view(B, nC, Lc).float()
    s = torch.zeros(B, nC, C, M, dtype=torch.complex64, device=u.device)
    loc = []
    for i in range(Lc):
        di = dc[:, :, i, :, None] if per_ch else dc[:, :, i, None, None]
        s = torch.exp(di * a) * s + uc[:, :, i, :, None]
        loc.append(s)
    loc = torch.stack(loc, 2)                                            # (B,nC,Lc,C,M) local scans
    cum = dc.cumsum(2)                                                    # elapsed time inside the chunk
    P = torch.exp((cum[..., None] if per_ch else cum[..., None, None]) * a)  # (B,nC,Lc,C,M) e^{a c_t}
    carry = [torch.zeros(B, C, M, dtype=torch.complex64, device=u.device) if s0 is None else s0.to(torch.complex64)]
    for c in range(nC - 1):
        carry.append(loc[:, c, -1] + P[:, c, -1] * carry[-1])
    carry = torch.stack(carry, 1)                                         # (B,nC,C,M) state before each chunk
    full = loc + P * carry[:, :, None]
    return full.reshape(B, nC * Lc, C, M)[:, :T]


def _scan_logspace(u, dt, a, s0):
    """the same recurrence, CPU form (faster there): exact chunked scan in log space, complex128 inside a chunk,
    s_t = e^{a c_t} (s_prev + sum_{j<=t} e^{-a c_j} u_j), c = elapsed time inside the chunk (|e^{-a c}| <= e^600)"""
    B, T, C = u.shape
    a64 = a.to(torch.complex128)
    s = torch.zeros(B, C, a.shape[1], dtype=torch.complex128, device=u.device) if s0 is None else s0.to(torch.complex128)
    chunk = int(max(1, min(T, 150.0 / max(float(dt.max()), 1e-6))))
    out = []
    for st in range(0, T, chunk):
        c = dt[:, st:st + chunk].double().cumsum(1)[..., None, None]           # (B,n,1,1)
        lc, oc = -a64.real * c, a64.imag * c
        E, cs, sn = torch.exp(lc), torch.cos(oc), torch.sin(oc)
        acc = torch.cumsum(torch.complex(E * cs, -E * sn) * u[:, st:st + chunk, :, None].double(), 1)
        sc = torch.complex(cs / E, sn / E) * (acc + s[:, None])
        out.append(sc.to(torch.complex64))
        s = sc[:, -1]
    return torch.cat(out, 1)


def conv_seq(conv, u, dt, q, s0, checkpoint=False, need_state=True):
    """CTConv over a segment with an initial state; returns (y (B,T,C), final state (B,C,M) complex64).
    Rows with a regular clock (constant dt and q) use FFT convolution grouped by (dt, q); other rows the scan."""
    a, cc = conv.a_cc()
    B, T, C = u.shape
    dt = dt.clamp(max=DT_MAX)
    q = q.clamp(max=conv.qmax)
    if dt.dim() == 3:  # per-channel clocks (selective): the scan for every row
        def run_pc(u_, d_, q_, s0_):
            s_ = _scan2(u_, d_, a, s0_)
            return (s_ * (cc[None, None] * torch.exp(q_[..., None].float() * a))).sum(-1).real.to(u_.dtype), s_[:, -1]
        if checkpoint and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint as ckpt
            return ckpt(run_pc, u, dt, q, s0, use_reentrant=False)
        return run_pc(u, dt, q, s0)
    y = torch.empty_like(u)
    sT = torch.empty(B, C, a.shape[1], dtype=torch.complex64, device=u.device)
    regular = (dt == dt[:, :1]).all(1) & (q == q[:, :1]).all(1)
    pairs = torch.stack([dt[:, 0], q[:, 0]], 1)
    uniq, inv = torch.unique(pairs, dim=0, return_inverse=True)
    reg_cpu, inv_cpu = regular.tolist(), inv.tolist()                     # one host sync for the grouping
    j = torch.arange(T, dtype=torch.float32, device=u.device)
    groups = {}
    for r, (ok, g) in enumerate(zip(reg_cpu, inv_cpu)):
        groups.setdefault(g if ok else -1, []).append(r)
    for g, rows in groups.items():
        idx = torch.tensor(rows, device=u.device)
        ug = u[idx]
        s0g = None if s0 is None else s0[idx]
        if g >= 0:
            d0, q0 = uniq[g, 0].float(), uniq[g, 1].float()
            ccq = cc * torch.exp(q0 * a)                                  # (C,M)
            k = (ccq[:, None, :] * torch.exp(a[:, None, :] * (d0 * j)[None, :, None])).sum(-1).real
            yg = fft_causal_conv(ug, k).to(u.dtype)
            sg = torch.zeros(len(rows), C, a.shape[1], dtype=torch.complex64, device=u.device)
            if need_state:
                Ej = torch.exp(a[None] * (d0 * (T - 1 - j))[:, None, None])  # (T,C,M)
                sg = torch.einsum("btc,tcm->bcm", ug.to(torch.complex64), Ej)
            if s0g is not None:
                E1 = torch.exp(a[None] * (d0 * (j + 1))[:, None, None])
                yg = yg + torch.einsum("bcm,tcm->btc", s0g, ccq[None] * E1).real
                if need_state:
                    sg = sg + torch.exp(a * d0 * T)[None] * s0g
        else:
            dg, qg = dt[idx], q[idx]
            scan = _scan2  # (the log-space CPU form, _scan_logspace, measured slower: 4.5 s vs 3.6 s per weather step)

            def run(ug_, dg_, qg_, s0g_):
                s_ = scan(ug_, dg_, a, s0g_)
                ccq_ = cc[None, None] * torch.exp(qg_[..., None, None].float() * a)
                return (s_ * ccq_).sum(-1).real, s_[:, -1]
            if checkpoint and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint as ckpt
                yg, sg = ckpt(run, ug, dg, qg, s0g, use_reentrant=False)
            else:
                yg, sg = run(ug, dg, qg, s0g)
        y = y.index_copy(0, idx, yg.to(u.dtype))
        sT = sT.index_copy(0, idx, sg.to(torch.complex64))
    return y, sT


def branch_seq(br, x, dt, q, s0, checkpoint=False, need_state=True):
    n = rms(x)
    y, s = conv_seq(br.conv, n, dt, q, s0, checkpoint, need_state)
    return br.mix(n, y), s


class Selective(nn.Module):
    """the branch sets its own clock: rho = softplus(c + (n A) B) per channel, dt_eff = rho * dt (born rho = 1).
    In continuous time this is the selectivity of Mamba (its Delta is a learned time step): content decides how fast
    each oscillator forgets. Real gaps are multiplied, so the semigroup holds event by event."""

    def __init__(self, C, rank=16):
        super().__init__()
        self.sel_a = nn.Parameter(torch.zeros(C, rank))
        self.sel_b = nn.Parameter(torch.randn(rank, C) * 0.02)
        self.sel_c = nn.Parameter(torch.full((C,), math.log(math.e - 1)))

    def forward(self, n):
        return Fn.softplus(self.sel_c + (n @ self.sel_a) @ self.sel_b)


class ChannelMLP(nn.Module):
    def __init__(self, C, expand):
        super().__init__()
        self.m1 = nn.Linear(C, expand * C)
        self.m2 = nn.Linear(expand * C, C)
        nn.init.zeros_(self.m2.weight); nn.init.zeros_(self.m2.bias)  # born off

    def forward(self, n):
        return self.m2(Fn.silu(self.m1(n)))


class PhaseAttention(nn.Module):
    """content-addressed phase memory inside the trunk (the paper's bind / unbind with LEARNED keys): every event
    writes its value under the phase key theta_k = n W_k and every event reads with the phase query theta_q = n W_q;
    the match is the phase kernel <e^{i theta_q}, e^{i theta_k}> = mean cos(theta_q - theta_k), i.e. linear attention
    with the feature map [cos, sin]. Each head forgets at its own learned continuous-time rate, so the state is constant
    in size (heads x 2 d_k x d_v), carried from segment to segment, and the parallel and recurrent forms are equal.
    Unlike the context-keyed memory (exact n-gram matches), similar content retrieves similar content."""

    def __init__(self, C, heads=4, dk=None, hl=(4.0, 1024.0)):
        super().__init__()
        dk = dk or C // 2
        assert dk % heads == 0 and C % heads == 0
        self.H, self.dk, self.dv = heads, dk // heads, C // heads
        g = 1.0 / math.sqrt(C)
        self.wq = nn.Parameter(torch.randn(C, dk) * g)
        self.wk = nn.Parameter(torch.randn(C, dk) * g)
        self.wv = nn.Parameter(torch.randn(C, C) * g)
        self.wo = nn.Parameter(torch.zeros(C, C))                          # born off
        half = torch.logspace(math.log10(hl[0]), math.log10(hl[1]), heads)
        self.logmu = nn.Parameter(torch.log(math.log(2) / half))

    def init_state(self, B, device):
        return torch.zeros(B, self.H, 2 * self.dk, self.dv, device=device)

    def phi(self, th):
        B, T, _ = th.shape
        th = th.view(B, T, self.H, self.dk)
        return torch.cat([torch.cos(th), torch.sin(th)], -1).transpose(1, 2) / math.sqrt(self.dk)  # (B,H,T,2dk)

    def forward(self, n, dt, S0=None, chunk=512, need_state=True):
        B, T, C = n.shape
        fq, fk = self.phi(n @ self.wq), self.phi(n @ self.wk)
        v = (n @ self.wv).view(B, T, self.H, self.dv).transpose(1, 2)        # (B,H,T,dv)
        mu = self.logmu.exp()
        tau = dt.float().cumsum(1)
        S = self.init_state(B, n.device).to(n.dtype) if S0 is None else S0.to(n.dtype)
        outs, t_prev = [], torch.zeros(B, 1, device=n.device)
        for c0 in range(0, T, chunk):
            q_, k_, v_, tc = fq[:, :, c0:c0 + chunk], fk[:, :, c0:c0 + chunk], v[:, :, c0:c0 + chunk], tau[:, c0:c0 + chunk]
            m_ = tc.shape[1]
            gap = (tc[:, :, None] - tc[:, None, :]).clamp(min=0)
            low = torch.tril(torch.ones(m_, m_, dtype=torch.bool, device=n.device))
            D = torch.exp(-mu[None, :, None, None] * gap[:, None]) * low   # (B,H,m,m), the current event included
            o = torch.matmul(torch.matmul(q_, k_.transpose(-1, -2)) * D, v_)
            o = o + torch.exp(-mu[None, :, None] * (tc - t_prev)[:, None])[..., None] * torch.matmul(q_, S)
            outs.append(o)
            if need_state or c0 + chunk < T:
                t_end = tc[:, -1:]
                w = torch.exp(-mu[None, :, None] * (t_end - tc)[:, None])     # (B,H,m)
                S = torch.exp(-mu[None, :] * (t_end - t_prev))[..., None, None] * S + torch.matmul((k_ * w[..., None]).transpose(-1, -2), v_)
                t_prev = t_end
        o = torch.cat(outs, 2)                                              # (B,H,T,dv)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6)          # per-head RMS norm
        return o.transpose(1, 2).reshape(B, T, C) @ self.wo, S


# ---------------------------------------------------------------------------------------------- the model
class Oll(OneMachine):
    CHECKPOINT = False  # recompute the irregular-clock scan in backward (set True on GPUs: saves memory)

    def __init__(self, streams, R=128, L=3, M=8, RM=1024, mem_orders=(1, 4, 8, 12), copy_out=True, clock=True,
                 seasonal=True, anticipate=True, mem_heads=1, head_halflife=(), chunk=512, seed=0, family="sqrt_p",
                 selective=False, mlp=0, attn_every=0, attn_heads=4, anchor=False, slow_in_trunk=True):
        super().__init__(streams, R=R, L=L, M=M, family=family, seed=seed, RM=RM, mem_orders=mem_orders, anticipate=anticipate,
                         clock=clock, query_head=False, seasonal=seasonal, copy_out=copy_out)
        assert 0 not in self.mem_orders, "the meaning memory (order 0) was dropped (runs/ablate)"
        self.H, self.chunk = mem_heads, chunk
        self.config = dict(R=R, L=L, M=M, RM=RM, mem_orders=list(mem_orders), copy_out=copy_out, clock=clock, seasonal=seasonal,
                           anticipate=anticipate, mem_heads=mem_heads, head_halflife=list(head_halflife), chunk=chunk, seed=seed,
                           family=family, selective=selective, mlp=mlp, attn_every=attn_every, attn_heads=attn_heads, anchor=anchor, slow_in_trunk=slow_in_trunk,
                           streams=[(s.name, s.kind, s.scale, list(s.window), s.n_symbols) for s in streams[:self.n_in]])
        # anchored context keys: in a text stream a context never reaches back across a line break, so "\nChad:" is the
        # same key whatever text came before it (what was read under a line is found again from that line alone)
        self.anchor = anchor
        # slow memory heads read into the trunk input (True) or only through the gated copy read-out (False): with
        # False, the noise of thousands of superposed old pairs never enters perception; the copy gate (familiarity of
        # the slow keys) decides when the long-term memory is used
        self.slow_in_trunk = slow_in_trunk
        self.register_buffer("is_text", torch.tensor([st.kind == "discrete" and st.n_symbols == 256 for st in self.streams]), persistent=False)
        # trunk extensions (each off by default; off == the paper's machine)
        self.selective, self.mlp = selective, mlp
        if selective:
            self.selF = nn.ModuleList([Selective(R) for _ in range(L)]); self.selG = nn.ModuleList([Selective(R) for _ in range(L)])
        if mlp:
            self.mlpF = nn.ModuleList([ChannelMLP(R, mlp) for _ in range(L)]); self.mlpG = nn.ModuleList([ChannelMLP(R, mlp) for _ in range(L)])
        self.attn_blocks = [i for i in range(L) if attn_every and i % attn_every == attn_every - 1]
        if self.attn_blocks:
            self.attF = nn.ModuleList([PhaseAttention(R, heads=attn_heads) for _ in self.attn_blocks])
        if mem_heads > 1:
            hl = torch.tensor(list(head_halflife) or [10.0 ** (2 + 2 * i / (mem_heads - 1)) for i in range(mem_heads - 1)], dtype=torch.float32)
            assert len(hl) == mem_heads - 1
            no_ = len(self.mem_orders)
            self.mem_logmu_extra = nn.Parameter(torch.log(math.log(2) / hl))     # extra heads: slower forgetting
            # every (order, extra head) has its own read weight and copy gain, so a slow head can keep only the long,
            # specific contexts (orders 8, 12: one exact earlier occurrence) and drop the short ones (many matches)
            self.mem_slow_logw = nn.Parameter(torch.full((no_, mem_heads - 1), math.log(0.1 / no_)))  # born weak
            if copy_out:
                self.copy_gain_slow = nn.Parameter(torch.full((no_, mem_heads - 1), 1.0))
                self.gate_km = nn.Parameter(torch.zeros(no_ * mem_heads))
        # discrete read-out codes of every candidate, computed once in float64 (phases of large x * f need it)
        for i, st in enumerate(self.streams):
            if st.kind == "discrete":
                cand = torch.arange(st.n_symbols, dtype=torch.float64)
                ph = cand[:, None] * (self.f / st.scale)
                ph = 2 * math.pi * (ph - torch.floor(ph))
                amp = self.A if self.readout_amp else torch.ones_like(self.A)
                self.register_buffer(f"E{i}", (amp * torch.exp(-1j * ph)).T.to(torch.complex64).contiguous(), persistent=False)  # (R, n)
        self.register_buffer("is_cont", torch.tensor([st.kind == "continuous" for st in self.streams]), persistent=False)
        self.register_buffer("unbind", torch.exp(-1j * self.psi).to(torch.complex64), persistent=False)  # (S, R) e^{-i psi_s}
        for i, st in enumerate(self.streams):
            if st.kind == "continuous":
                self.register_buffer(f"G32_{i}", getattr(self, f"G{i}").to(torch.complex64), persistent=False)

    @staticmethod
    def upgrade_state_dict(sd):
        """checkpoints written before the per-(order, head) weights (one weight per extra head, mem_head_logw) are
        converted exactly: w[o, h] = w_order[o] * w_head[h], copy[o, h] = copy_gain[o] * w_head[h]"""
        if "mem_head_logw" not in sd:
            return sd
        sd = dict(sd)
        hl = sd.pop("mem_head_logw")                                         # (H-1,)
        lw = sd["mem_order_logw"] if "mem_order_logw" in sd else torch.zeros(1)
        no = lw.shape[0]
        sd["mem_slow_logw"] = (lw - math.log(no))[:, None] + hl[None, :]
        if "copy_gain" in sd:
            sd["copy_gain_slow"] = sd["copy_gain"][:, None] * hl.exp()[None, :]
        return sd

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return super().load_state_dict(self.upgrade_state_dict(state_dict), strict=strict, assign=assign)

    # ------------------------------------------------------------------ memory timescales
    def head_mu(self):
        mu0 = self.mem_logmu.exp()[None]
        return mu0 if self.H == 1 else torch.cat([mu0, self.mem_logmu_extra.exp()])

    def read_weights(self):
        """(orders, heads) weights of the memory read into the trunk input, and of the copy read-out"""
        ow = torch.stack([torch.as_tensor(w, dtype=torch.float32, device=self.f.device) for w in self.order_weights()])[:, None]
        cg = self.copy_gain.float()[:, None] if self.copy_out else None
        if self.H > 1:
            ow = torch.cat([ow, self.mem_slow_logw.exp() * (1.0 if self.slow_in_trunk else 0.0)], 1)
            if self.copy_out:
                cg = torch.cat([cg, self.copy_gain_slow], 1)
        return ow, cg

    # ------------------------------------------------------------------ state
    def init_state(self, B):
        dev, no, H, R, RM = self.f.device, len(self.mem_orders), self.H, self.R, self.RM
        Mm = self.F[0].conv.c_re.shape[1]
        z = lambda: torch.zeros(B, R, Mm, dtype=torch.complex64, device=dev)
        st = dict(conv=[z() for _ in range(2 * self.L)], aconv=[z(), z()] if self.anticipate else [],
                  S=torch.zeros(no, B, H, RM, R, dtype=torch.complex64, device=dev),
                  hist=torch.zeros(B, max(self.mem_orders) - 1, RM, dtype=torch.float32, device=dev),
                  klast=torch.zeros(no, B, RM, dtype=torch.complex64, device=dev))
        if self.copy_out:
            st["Km"] = torch.zeros(no, B, H, RM, dtype=torch.complex64, device=dev)
        st["attn"] = [at.init_state(B, dev) for at in self.attF] if self.attn_blocks else []
        st["since_b"] = torch.full((B,), 1e9, device=dev)                   # events since the last line break (none yet)
        if self.seasonal:
            D = 2 * len(self.sea_n)
            c = lambda *sh: torch.zeros(*sh, dtype=torch.complex64, device=dev)
            st.update(sP=c(B, D, R), sQ=c(B, D, R), sp=c(B, D), sS0=c(B, R), sC0=torch.zeros(B, device=dev),
                      st_last=torch.full((B,), float("nan"), dtype=torch.float64, device=dev))
        return st

    @staticmethod
    def detach_state(st):
        return {k: ([x.detach() for x in v] if isinstance(v, list) else (v.detach() if torch.is_tensor(v) else v)) for k, v in st.items()}

    @staticmethod
    def select_state(st, idx):
        """rows idx of a batched state (e.g. to continue some streams and restart others)"""
        out = {}
        for k, v in st.items():
            if isinstance(v, list):
                out[k] = [x[idx] for x in v]
            elif k in ("S", "klast", "Km"):
                out[k] = v[:, idx]
            else:
                out[k] = v[idx]
        return out

    # ------------------------------------------------------------------ phase memory, chunked
    def context_keys_anchored(self, P, orders, dist):
        """as context_keys, but the term i (the event i steps back) enters only where it is not behind the last line
        break: dist (B,T) = events since the last break (0 at the break itself)"""
        out, acc, done, T = {}, P, 1, P.shape[1]
        from .one import _Perm
        for n in sorted(set(orders)):
            for i in range(done, n):
                if i < T:
                    term = Fn.pad(_Perm.apply(P[:, :-i], self.ctx_perm[i], self.ctx_inv[i]), (0, 0, i, 0))
                    acc = acc + term * (dist >= i)[..., None].to(term.dtype)
            done = max(done, n)
            out[n] = acc
        return out

    def mem_phases32(self, x, s):
        return torch.remainder(self.mem_phases(x, s), 2 * math.pi).float()

    def memory_seq(self, x, s, ph, dt, st, wg=None, need_state=True):
        """r (B,T,2R), copy features, new memory state. Chunk-wise exact form of OneMachine.memory_read:
        r_t = sum_o w_o sum_h w_h [ sum_{j<t} e^{-mu_h (tau_t - tau_j)} <K_t, W_j>/RM v_j + e^{-mu_h tau_t} <K_t, S_h>/RM ]
        with W_j = K_{j-1} (the context before event j), S_h the carried memory matrix (RM x R per order and head)."""
        B, T = x.shape
        H, R, RM, no = self.H, self.R, self.RM, len(self.mem_orders)
        P = self.mem_phases32(x, s)
        nh = st["hist"].shape[1]
        Pf = torch.cat([st["hist"], P], 1)
        if self.anchor:
            is_b = (x.round() == 10) & self.is_text[s]
            idx = torch.arange(T, device=x.device, dtype=torch.float32)[None].expand(B, T)
            last_b = torch.cummax(torch.where(is_b, idx, torch.full_like(idx, -1e12)), 1).values
            prev = st.get("since_b", torch.full((B,), 1e9, device=x.device)).float()
            d = torch.where(last_b >= 0, idx - last_b, idx + 1 + prev[:, None])        # events since the last break
            dpf = torch.cat([torch.full((B, nh), 1e9, device=x.device), d], 1)
            CK = self.context_keys_anchored(Pf, list(self.mem_orders), dpf)
        else:
            d = None
            CK = self.context_keys(Pf, list(self.mem_orders))
        ph32 = torch.remainder(ph, 2 * math.pi).float()
        v = torch.polar(torch.ones_like(ph32), ph32)
        wgf = None
        if wg is not None:  # salience-gated writing: event j is stored (and counted as familiar) with strength wg_j
            v = v * wg[..., None].to(v.dtype)
            wgf = wg.float()
        mu = self.head_mu().float()                                        # (H,)
        W_read, W_copy = self.read_weights()                                # (no, H)
        tau = dt.float().cumsum(1)
        r = 0
        rc = 0
        kms, S_new, K_new, kl_new = [], [], [], []
        C = self.chunk
        for o, n in enumerate(self.mem_orders):
            k = unit32(CK[n][:, nh:])                                       # (B,T,RM)
            w = torch.cat([st["klast"][o][:, None], k[:, :-1]], 1)
            So = st["S"][o]
            Ko = st["Km"][o] if self.copy_out else None
            ro, kmo = [], []
            t_prev = torch.zeros(B, 1, device=x.device)
            carried = bool(st.get("_started", True))
            for c0 in range(0, T, C):
                kc, wc, vc, tc = k[:, c0:c0 + C], w[:, c0:c0 + C], v[:, c0:c0 + C], tau[:, c0:c0 + C]
                n_ = kc.shape[1]
                sim = torch.matmul(kc, wc.conj().transpose(1, 2)) / RM       # (B,n,n)
                low = torch.tril(torch.ones(n_, n_, dtype=torch.bool, device=x.device), -1)
                gap = (tc[:, :, None] - tc[:, None, :]).clamp(min=0)
                D = torch.exp(-mu[None, :, None, None] * gap[:, None]) * low  # (B,H,n,n)
                A = sim[:, None] * D                                         # (B,H,n,n) complex
                rh = torch.matmul(A, vc[:, None])                            # (B,H,n,R)
                if carried:
                    dec_in = torch.exp(-mu[None, :, None] * (tc - t_prev)[:, None])  # (B,H,n)
                    rh = rh + torch.matmul(kc[:, None], So) / RM * dec_in[..., None]
                ro.append(rh)
                if self.copy_out:
                    fam = (A if wgf is None else A * wgf[:, None, None, c0:c0 + C]).sum(-1)   # (B,H,n)
                    if carried:
                        fam = fam + torch.einsum("btm,bhm->bht", kc, Ko) / RM * dec_in
                    kmo.append(fam.abs())
                if need_state or c0 + C < T:
                    t_end = tc[:, -1:]
                    wj = torch.exp(-mu[None, :, None] * (t_end - tc)[:, None])     # (B,H,n)
                    dec_s = torch.exp(-mu[None, :] * (t_end - t_prev))             # (B,H)
                    upd = torch.matmul((wc.conj().transpose(1, 2)[:, None] * wj[:, :, None, :]), vc[:, None])  # (B,H,RM,R)
                    So = dec_s[..., None, None] * So + upd
                    if self.copy_out:
                        wjk = wj if wgf is None else wj * wgf[:, None, c0:c0 + C]
                        Ko = dec_s[..., None] * Ko + torch.einsum("bjm,bhj->bhm", wc.conj(), wjk.to(wc.dtype))
                    t_prev = t_end
                    carried = True
            ro = torch.cat(ro, 2)                                            # (B,H,T,R)
            r = r + (ro * W_read[o][None, :, None, None]).sum(1)              # (B,T,R)
            if self.copy_out:
                rc = rc + (ro * W_copy[o][None, :, None, None]).sum(1)
                kms.append(torch.cat(kmo, 2).permute(0, 2, 1))               # (B,T,H)
                K_new.append(Ko)
            S_new.append(So); kl_new.append(k[:, -1])
        new = dict(S=torch.stack(S_new), klast=torch.stack(kl_new), hist=Pf[:, -nh:] if nh else st["hist"])
        new["since_b"] = d[:, -1] if d is not None else st.get("since_b", torch.full((B,), 1e9, device=x.device))
        if self.copy_out:
            new["Km"] = torch.stack(K_new)
        cp = None
        if self.copy_out:
            km = torch.cat(kms, -1).float()                                  # (B,T,no*H): order-major
            cp = (torch.cat([rc.real, rc.imag], -1), km)
        return torch.cat([r.real, r.imag], -1), cp, new

    # ------------------------------------------------------------------ seasonal memory, chunked with state
    def seasonal_seq(self, ph, t_in, t_out, st):
        """parallel within the segment + the carried constant-size state; equals OneMachine.seasonal_read when the
        state is empty and OneMachine's streaming seasonal write/query event by event"""
        B, T = t_in.shape
        mu = self.sea_logmu.exp().double()
        v = torch.polar(torch.ones_like(ph), ph).to(torch.complex64)
        ok_in, ok_out = torch.isfinite(t_in), torch.isfinite(t_out)
        ti = torch.where(ok_in, t_in, torch.zeros_like(t_in)).double()
        kq, kk = self.sea_key(t_out).to(torch.complex64), self.sea_key(t_in).to(torch.complex64)
        Kmat = 1.0 + torch.matmul(kq, kk.conj().transpose(1, 2)).real        # (B,T,T)
        age = (ti[:, :, None] - ti[:, None, :]).clamp(min=0)
        tril = torch.tril(torch.ones(T, T, dtype=torch.bool, device=ph.device))
        W = Kmat * torch.exp(-mu * age).float() * tril * (ok_in[:, None, :] & ok_out[:, :, None])
        num = torch.matmul(W.to(v.dtype), v * ok_in[..., None])
        den = W.sum(-1)
        last = st["st_last"]
        has = torch.isfinite(last)
        # carried state, decayed from its last write to each query event's own time
        # an event without a time of its own sees the state as of its last write (as the streaming form does)
        fac = torch.where(has[:, None] & ok_in, torch.exp(-mu * (ti - torch.nan_to_num(last)[:, None]).clamp(min=0)),
                          has[:, None].double().expand_as(ti)).float()       # (B,T)
        num = num + fac[..., None] * (st["sS0"][:, None] + 0.5 * (torch.einsum("btd,bdr->btr", kq, st["sP"]) + torch.einsum("btd,bdr->btr", kq.conj(), st["sQ"])))
        den = den + fac * (st["sC0"][:, None] + torch.einsum("btd,bd->bt", kq, st["sp"]).real)
        rr = num / (den[..., None] + 1e-6) * ok_out[..., None]
        # new state: decay everything to the last finite input time of the segment
        idx = torch.arange(T, device=ph.device)[None].expand(B, T)
        lastpos = torch.where(ok_in, idx, torch.full_like(idx, -1)).max(1).values
        any_new = lastpos >= 0
        t_end = torch.where(any_new, ti.gather(1, lastpos.clamp(min=0)[:, None])[:, 0], torch.nan_to_num(last))
        wj = (torch.exp(-mu * (t_end[:, None] - ti).clamp(min=0)) * ok_in).float()  # (B,T)
        dec = torch.where(has, torch.exp(-mu * (t_end - torch.nan_to_num(last)).clamp(min=0)), torch.ones_like(t_end)).float()
        vw = v * wj[..., None]
        new = dict(sP=dec[:, None, None] * st["sP"] + torch.einsum("btd,btr->bdr", kk.conj(), vw),
                   sQ=dec[:, None, None] * st["sQ"] + torch.einsum("btd,btr->bdr", kk, vw),
                   sp=dec[:, None] * st["sp"] + torch.einsum("btd,bt->bd", kk.conj(), wj.to(kk.dtype)),
                   sS0=dec[:, None] * st["sS0"] + vw.sum(1), sC0=dec * st["sC0"] + wj.sum(1),
                   st_last=torch.where(any_new, t_end, last))
        return torch.cat([rr.real, rr.imag], -1).float(), new

    # ------------------------------------------------------------------ trunk branches with their extensions
    def _branch(self, kind, i, x, dt, q, s0, a0, ck=False, ns=True):
        """one reversible-block branch: oscillator mixer (+ own clock, + channel MLP, + phase attention)"""
        br = (self.F if kind == "F" else self.G)[i]
        n = rms(x)
        if self.selective:
            rho = (self.selF if kind == "F" else self.selG)[i](n)
            y, s = conv_seq(br.conv, n, dt[..., None] * rho, q[..., None] * rho, s0, ck, ns)
        else:
            y, s = conv_seq(br.conv, n, dt, q, s0, ck, ns)
        out = br.mix(n, y)
        if self.mlp:
            out = out + (self.mlpF if kind == "F" else self.mlpG)[i](n)
        a_new = None
        if kind == "F" and i in self.attn_blocks:
            o, a_new = self.attF[self.attn_blocks.index(i)](n, dt, a0, self.chunk, ns)
            out = out + o
        return out, s, a_new

    def trunk_from(self, e, dt, q):
        """full pass of the trunk from a fresh state (the function that the inverse below inverts)"""
        x1, x2 = e[..., : self.R], e[..., self.R:]
        for i, P in enumerate(self.P):
            x1 = x1 + self._branch("F", i, x2, dt, q, None, None, ns=False)[0]
            x2 = x2 + self._branch("G", i, x1, dt, q, None, None, ns=False)[0]
            x1, x2 = P(x1, x2)
        return torch.cat([x1, x2], -1)

    def inverse(self, h, dt, q):
        y1, y2 = h[..., : self.R], h[..., self.R:]
        for i in reversed(range(self.L)):
            y1, y2 = self.P[i].inverse(y1, y2)
            y2 = y2 - self._branch("G", i, y1, dt, q, None, None, ns=False)[0]
            y1 = y1 - self._branch("F", i, y2, dt, q, None, None, ns=False)[0]
        return torch.cat([y1, y2], -1)

    # ------------------------------------------------------------------ the whole machine on a segment
    def forward_seq(self, x, s, dt, q, t_in=None, t_out=None, state=None, wg=None, need_state=True):
        """features h (B,T,D), anticipation features ha (or None), state after the segment"""
        B, T = x.shape
        st = self.init_state(B) if state is None else state
        if state is None:
            st["_started"] = False
        c, ph = self.code(x, s)
        r, cp, new = self.memory_seq(x, s, ph, dt, st, wg, need_state)
        e = c + self.mem_beta[s][..., None] * r * float(self.A.mean())
        if self.clock and t_in is not None:
            e = e + self.clock_code(t_in) @ self.clock_in.T + self.clock_code(t_out) @ self.clock_out.T
        ck, ns = self.CHECKPOINT, need_state
        x1, x2 = e[..., : self.R], e[..., self.R:]
        convs, atts = [], []
        for i, P in enumerate(self.P):
            a0 = st["attn"][self.attn_blocks.index(i)] if (state is not None and i in self.attn_blocks) else None
            f_, s1, an = self._branch("F", i, x2, dt, q, st["conv"][2 * i] if state is not None else None, a0, ck, ns); x1 = x1 + f_
            g_, s2, _ = self._branch("G", i, x1, dt, q, st["conv"][2 * i + 1] if state is not None else None, None, ck, ns); x2 = x2 + g_
            x1, x2 = P(x1, x2)
            convs += [s1, s2]
            if an is not None:
                atts.append(an)
        h = self.features(torch.cat([x1, x2], -1))
        if self.seasonal:
            if t_in is not None and bool(torch.isfinite(t_in).any()):
                rs, sea = self.seasonal_seq(ph, t_in, t_out, st)
                h = h + self.sea_gain * rs
                new.update(sea)
            else:  # no clock in this segment (text, audio): the seasonal state is untouched
                new.update({k: st[k] for k in ("sP", "sQ", "sp", "sS0", "sC0", "st_last")})
        if self.copy_out:
            h = self.copy_features(h, *cp)
        new["conv"] = convs
        new["attn"] = atts
        ha = None
        if self.anticipate:
            z = torch.zeros_like(dt)
            a1, a2 = e[..., : self.R], e[..., self.R:]
            fa, sa1 = branch_seq(self.AF, a2, dt, z, st["aconv"][0] if state is not None else None, ck, ns); a1 = a1 + fa
            ga, sa2 = branch_seq(self.AG, a1, dt, z, st["aconv"][1] if state is not None else None, ck, ns); a2 = a2 + ga
            ha = rms(torch.cat([a1, a2], -1)) * self.again
            new["aconv"] = [sa1, sa2]
        else:
            new["aconv"] = []
        return h, ha, new

    def forward_all(self, x, s, dt, q, wg=None, t_in=None, t_out=None):
        h, ha, _ = self.forward_seq(x, s, dt, q, t_in, t_out, None, wg, need_state=False)
        return h, ha

    def forward(self, x, s, dt, q, wg=None, t_in=None, t_out=None):
        return self.forward_all(x, s, dt, q, wg, t_in, t_out)[0]

    def step(self, x, s, dt, q, st, wg=None, t_in=None, t_out=None):
        """one event per stream: x, s, dt, q (B,) -> features (B,D), new state (anticipation features in st['h_ant'])"""
        f = lambda v: None if v is None else v[:, None]
        h, ha, new = self.forward_seq(x[:, None], s[:, None], dt[:, None], q[:, None], f(t_in), f(t_out), st, f(wg))
        if ha is not None:
            new["h_ant"] = ha[:, 0]
        return h[:, 0], new

    # ------------------------------------------------------------------ output, float32, vectorised over streams
    def coeffs32(self, h, s_out):
        c = torch.complex(h[..., : self.R].float(), h[..., self.R: 2 * self.R].float()) * self.out_logscale.exp()
        return c * self.unbind[s_out]

    def amp32(self, c, x, st):
        """|s(x)|^2 = |sum_k c_k e^{-i 2 pi x f_k / scale}|^2 (flat amplitude); the phase is wrapped in float64 first"""
        ph = x.to(torch.float64)[..., None] * (self.f / st.scale)
        ph = (2 * math.pi * (ph - torch.floor(ph))).float()
        amp = (self.A if self.readout_amp else torch.ones_like(self.A)).float()
        sr = (c.real * torch.cos(ph) + c.imag * torch.sin(ph)) * amp
        si = (c.imag * torch.cos(ph) - c.real * torch.sin(ph)) * amp
        return sr.sum(-1) ** 2 + si.sum(-1) ** 2

    def discrete_logits(self, c, st):
        i = self.streams.index(st)
        s = c.to(torch.complex64) @ getattr(self, f"E{i}")
        if self.DISCRETE_READOUT == "phase":
            return s.real.float()
        return (s.real ** 2 + s.imag ** 2 + 1e-9).log().float()

    def symbol_logp(self, h, i):
        st = self.streams[i]
        sid = torch.full(h.shape[:-1], i, dtype=torch.long, device=h.device)
        lt = torch.log_softmax(self.discrete_logits(self.coeffs32(h, sid), st) * self.sym_logtemp[i].exp(), -1)
        if not self.copy_out or h.shape[-1] == 2 * self.R:
            return lt
        hc, g = h[..., 2 * self.R: 4 * self.R], h[..., 4 * self.R]
        lc = torch.log_softmax(self.discrete_logits(self.coeffs32(hc, sid), st) * self.copy_logtemp.exp(), -1)
        lam = torch.sigmoid(g.float())[..., None]
        return torch.logaddexp(torch.log1p(-lam + 1e-6) + lt, torch.log(lam + 1e-6) + lc)

    def nll(self, h, s_out, y):
        """negative log-likelihood per element; one host sync (the set of streams present)"""
        out = torch.zeros(y.shape, dtype=torch.float32, device=y.device)
        for i in torch.unique(s_out).tolist():
            st = self.streams[i]
            m = s_out == i
            if st.kind == "continuous":
                c = self.coeffs32(h[m], torch.full((int(m.sum()),), i, dtype=torch.long, device=h.device))
                Z = ((c @ getattr(self, f"G32_{i}")) * c.conj()).sum(-1).real
                s2 = self.amp32(c, y[m], st)
                out[m] = -(s2 + 1e-9 * Z).log() + Z.log()
            elif self.copy_out:
                out[m] = -self.symbol_logp(h[m], i).gather(-1, y[m].long()[:, None])[:, 0]
            else:
                lg = self.discrete_logits(self.coeffs32(h[m], torch.full((int(m.sum()),), i, dtype=torch.long, device=h.device)), st) * self.sym_logtemp[i].exp()
                out[m] = Fn.cross_entropy(lg, y[m].long(), reduction="none")
        return out

    # ------------------------------------------------------------------ recall: decode the next symbol from the memory alone
    @torch.no_grad()
    def memory_logits(self, state, stream, min_order=8, heads=None):
        """log-scores of the next symbol of a discrete stream read from the phase memory only (no trunk, no learned
        read weights): every context order >= min_order (exact, specific contexts) of the given heads (default: the slow
        ones if any) is unbound with the current context key, equally weighted. This is what was written under this
        context, as the memory holds it."""
        hs = heads if heads is not None else (list(range(1, self.H)) if self.H > 1 else [0])
        r = 0
        for o, n in enumerate(self.mem_orders):
            if n >= min_order:
                for hh in hs:
                    r = r + torch.einsum("bm,bmr->br", state["klast"][o], state["S"][o][:, hh]) / self.RM
        c = r * self.unbind[stream]
        return self.discrete_logits(c, self.streams[stream])

    # ------------------------------------------------------------------ erase (Prop. 1): remove what a segment wrote
    def memory_delta(self, x, s, dt, state_before, t_in=None, t_out=None):
        """the memory state difference written by this segment, as of the segment's last event"""
        with torch.no_grad():
            _, _, after = self.forward_seq(x, s, dt, dt, t_in, t_out, {k: v for k, v in state_before.items()})
            zero = {k: v for k, v in state_before.items()}
            zero["S"] = torch.zeros_like(state_before["S"])
            if self.copy_out:
                zero["Km"] = torch.zeros_like(state_before["Km"])
            _, _, only = self.forward_seq(x, s, dt, dt, t_in, t_out, zero)
        d = dict(S=only["S"])
        if self.copy_out:
            d["Km"] = only["Km"]
        return d, float(dt.float().sum(1).max())

    def erase(self, state, delta, elapsed):
        """subtract a segment's writes, decayed by the time elapsed since the segment ended (per head)"""
        mu = self.head_mu().float()
        dec = torch.exp(-mu * elapsed).to(torch.complex64)                  # (H,)
        out = dict(state)
        out["S"] = state["S"] - delta["S"] * dec[None, None, :, None, None]
        if self.copy_out:
            out["Km"] = state["Km"] - delta["Km"] * dec[None, None, :, None]
        return out

    # ------------------------------------------------------------------ adapters (Sec. 5.6)
    def phase_state(self):
        return {k: v.detach().clone() for k, v in self.state_dict().items() if k.split(".")[-1] in PHASE_PARAMS}

    def phase_parameters(self):
        return [p for n, p in self.named_parameters() if n.split(".")[-1] in PHASE_PARAMS]
