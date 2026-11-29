"""LivingMachine (v3): the frozen OneMachine, rebuilt so that it can actually live on a stream.

Diagnosis of v2 (runs/speed/frozen_fast_s0.pt): the learned memory half-life is ~90 events and the slowest trunk mode
~70 events, so everything the model knows about its past is the last ~100 bytes. One shared decay has to trade span
against interference of the superposed pairs (noise ~ sqrt(N/RM)), and training on 128-byte windows with the state
reset never rewards a longer span. The trunk is linear time-invariant on text (dt = 1), so it cannot choose what to
keep (cf. S4 vs Mamba).

Changes (each a flag, defaults reproduce v2 exactly):
  mem_heads   H decay rates per memory order (half-lives 30 .. 30000 events, learnable), the value bank split across
              heads: fast heads keep exact recent detail, slow heads keep the gist of a whole document (multi-scale
              retention). Same bind / unbind algebra, same cost.
  chunked     the memory and the trunk run chunk by chunk with an explicit state (memory matrix per order and head,
              oscillator states, context-key history, last key): linear time in the length, exactly equal to the
              parallel form, and the state can be carried from one segment to the next (training on long documents
              by truncated backprop, and living: one call per event or per block, same code path).
  selective   the machine sets its own clock: dt_eff = dt * softplus(W n + b) per channel (born = dt). In continuous
              time this is the selectivity of Mamba (its Delta is a learned time step): content decides how fast each
              oscillator forgets. Sensors keep their real gaps (multiplied, so the semigroup per event holds).
  mlp         a channel MLP (expand x) in every branch, as in every modern block.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .one import OneMachine, OneBranch, unit32
from .model import rms, fft_causal_conv
from .continuous import DT_MAX


def conv_seq(conv, u, dt, q, s0):
    """CTConv with an initial state s0 (B,C,M complex64 or None); returns (y, final state).
    dt, q: (B,T) shared by all channels or (B,T,C) per channel (selective clock)."""
    a, cc = conv.a_cc()
    B, T, C = u.shape
    per_ch = dt.dim() == 3
    dt = dt.clamp(max=DT_MAX)
    q = q.clamp(max=conv.qmax)
    if not per_ch and bool((dt == dt[:, :1]).all()) and bool((q == q[:, :1]).all()) and bool((dt[:, 0] == dt[0, 0]).all()) and bool((q[:, 0] == q[0, 0]).all()):
        d0, q0 = dt[0, 0].float(), q[0, 0].float()
        j = torch.arange(T, dtype=torch.float32, device=u.device)
        ccq = cc * torch.exp(q0 * a)                                    # (C,M)
        k = (ccq[:, None, :] * torch.exp(a[:, None, :] * (d0 * j)[None, :, None])).sum(-1).real  # (C,T)
        y = fft_causal_conv(u, k).to(u.dtype)
        Ej = torch.exp(a[None] * (d0 * (T - 1 - j))[:, None, None])     # (T,C,M)
        sT = torch.einsum("btc,tcm->bcm", u.to(torch.complex64), Ej)
        if s0 is not None:
            E1 = torch.exp(a[None] * (d0 * (j + 1))[:, None, None])     # (T,C,M)
            y = y + torch.einsum("bcm,tcm->btc", s0, ccq[None] * E1).real
            sT = sT + torch.exp(a * d0 * T)[None] * s0
        return y, sT
    # general clock: chunked exact scan in log space, complex128 inside a chunk
    dtc = dt if per_ch else dt[..., None].expand(B, T, C)
    qc = q if per_ch else q[..., None].expand(B, T, C)
    a64 = a.to(torch.complex128)
    s = torch.zeros(B, C, a.shape[1], dtype=torch.complex128, device=u.device) if s0 is None else s0.to(torch.complex128)
    chunk = int(max(1, min(T, 150.0 / max(float(dtc.max()), 1e-6))))
    ys = []
    for st in range(0, T, chunk):
        uc = u[:, st:st + chunk]
        c = dtc[:, st:st + chunk].double().cumsum(1)[..., None]                 # (B,n,C,1)
        lc, oc = -a64.real * c, a64.imag * c
        E, cs, sn = torch.exp(lc), torch.cos(oc), torch.sin(oc)
        acc = torch.cumsum(torch.complex(E * cs, -E * sn) * uc[..., None].double(), 1)
        sc = torch.complex(cs / E, sn / E) * (acc + s[:, None])
        ccq = cc[None, None] * torch.exp(qc[:, st:st + chunk, :, None].float() * a)
        ys.append((sc.to(torch.complex64) * ccq).sum(-1).real)
        s = sc[:, -1]
    return torch.cat(ys, 1).to(u.dtype), s.to(torch.complex64)


class LiveBranch(OneBranch):
    def __init__(self, C, seed, M, selective=False, mlp=0):
        super().__init__(C, seed, M)
        self.selective, self.mlp = selective, mlp
        if selective:
            r = 16
            self.sel_a = nn.Parameter(torch.zeros(C, r)); self.sel_b = nn.Parameter(torch.randn(r, C) * 0.02)
            self.sel_c = nn.Parameter(torch.full((C,), math.log(math.e - 1)))  # softplus = 1: born with the real clock
        if mlp:
            self.m1 = nn.Linear(C, mlp * C); self.m2 = nn.Linear(mlp * C, C)
            nn.init.zeros_(self.m2.weight); nn.init.zeros_(self.m2.bias)

    def seq(self, x, dt, q, s0):
        n = rms(x)
        if self.selective:
            rho = Fn.softplus(self.sel_c + (n @ self.sel_a) @ self.sel_b)  # (B,T,C) clock speed per channel
            y, s = conv_seq(self.conv, n, dt[..., None] * rho, q[..., None] * rho, s0)
        else:
            y, s = conv_seq(self.conv, n, dt, q, s0)
        out = self.mix(n, y)
        if self.mlp:
            out = out + self.m2(Fn.silu(self.m1(n)))
        return out, s


class LivingMachine(OneMachine):
    def __init__(self, streams, mem_heads=1, selective=False, mlp=0, chunk=128, hl_min=30.0, hl_max=30000.0, **kw):
        super().__init__(streams, **kw)
        assert 0 not in self.mem_orders and not self.query_head, "v3 drops the meaning memory and the query head (runs/ablate)"
        R, L, M, seed = self.R, self.L, self.F[0].conv.c_re.shape[1], kw.get("seed", 0)
        assert R % mem_heads == 0
        self.H, self.chunk = mem_heads, chunk
        self.F = nn.ModuleList([LiveBranch(R, 2 * (seed * 100 + i), M, selective, mlp) for i in range(L)])
        self.G = nn.ModuleList([LiveBranch(R, 2 * (seed * 100 + i) + 1, M, selective, mlp) for i in range(L)])
        if self.anticipate:
            self.AF, self.AG = LiveBranch(R, 2 * (seed * 100 + 90), M), LiveBranch(R, 2 * (seed * 100 + 90) + 1, M)
        if mem_heads > 1:
            hl = torch.logspace(math.log10(hl_min), math.log10(hl_max), mem_heads)
            self.mem_logmu_h = nn.Parameter(torch.log(math.log(2) / hl))
            if self.copy_out:
                self.gate_km = nn.Parameter(torch.zeros(len(self.mem_orders) * mem_heads))

    def head_mu(self):
        return self.mem_logmu_h.exp() if self.H > 1 else self.mem_logmu.exp()[None]

    # ------------------------------------------------------------------ state
    def init_state(self, B):
        dev, no, H, R, RM = self.f.device, len(self.mem_orders), self.H, self.R, self.RM
        Mm = self.F[0].conv.c_re.shape[1]
        z = lambda: torch.zeros(B, R, Mm, dtype=torch.complex64, device=dev)
        st = dict(conv=[z() for _ in range(2 * self.L)], aconv=[z(), z()] if self.anticipate else [],
                  S=torch.zeros(no, B, H, RM, R // H, dtype=torch.complex64, device=dev),
                  hist=torch.zeros(B, max(self.mem_orders) - 1, RM, dtype=torch.float64, device=dev),
                  klast=torch.zeros(no, B, RM, dtype=torch.complex64, device=dev), started=False)
        if self.copy_out:
            st["Km"] = torch.zeros(no, B, H, RM, dtype=torch.complex64, device=dev)
        return st

    @staticmethod
    def detach_state(st):
        return {k: ([x.detach() for x in v] if isinstance(v, list) else (v.detach() if torch.is_tensor(v) else v)) for k, v in st.items()}

    # ------------------------------------------------------------------ memory, chunked
    def memory_seq(self, x, s, ph, dt, st):
        """r (B,T,2R) as in OneMachine.memory_read (H = 1, no carried state: identical), copy features, new state"""
        B, T = x.shape
        H, R, RM, no = self.H, self.R, self.RM, len(self.mem_orders)
        Rh = R // H
        P = self.mem_phases(x, s)
        nh = st["hist"].shape[1]
        Pf = torch.cat([st["hist"], P], 1)
        CKf = self.context_keys(Pf, list(self.mem_orders))
        v = torch.polar(torch.ones_like(ph), ph).to(torch.complex64).view(B, T, H, Rh)
        mu = self.head_mu().float()                                            # (H,)
        tau = dt.float().cumsum(1)                                             # (B,T), state time = 0
        ow = self.order_weights()
        r = torch.zeros(B, T, H, Rh, dtype=torch.complex64, device=x.device)
        rc = torch.zeros_like(r) if self.copy_out else None
        kms, S_new, K_new, kl_new = [], [], [], []
        C = self.chunk
        for o, n in enumerate(self.mem_orders):
            k = unit32(CKf[n][:, nh:])                                          # (B,T,RM)
            w = torch.cat([st["klast"][o][:, None], k[:, :-1]], 1)              # write key of event j = key before j
            So = st["S"][o]; Ko = st["Km"][o] if self.copy_out else None
            ro, kmo = [], []
            t_prev = torch.zeros(B, 1, device=x.device)
            for c0 in range(0, T, C):
                kc, wc, vc, tc = k[:, c0:c0 + C], w[:, c0:c0 + C], v[:, c0:c0 + C], tau[:, c0:c0 + C]
                n_ = kc.shape[1]
                sim = (kc @ wc.conj().transpose(1, 2)) / RM                      # (B,n,n) <K_t, W_j>
                low = torch.tril(torch.ones(n_, n_, dtype=torch.bool, device=x.device), -1)
                gap = (tc[:, :, None] - tc[:, None, :]).clamp(min=0)            # (B,n,n)
                D = torch.exp(-mu[None, :, None, None] * gap[:, None]) * low     # (B,H,n,n)
                A = sim[:, None] * D.to(sim.dtype)                              # (B,H,n,n)
                intra = torch.einsum("bhtj,bjhr->bthr", A, vc)
                dec_in = torch.exp(-mu[None, None, :] * (tc - t_prev)[..., None]).to(torch.complex64)  # (B,n,H)
                inter = torch.einsum("btm,bhmr->bthr", kc, So) / RM * dec_in[..., None]
                ro.append(intra + inter)
                if self.copy_out:
                    kmo.append((A.sum(-1).transpose(1, 2) + torch.einsum("btm,bhm->bth", kc, Ko) / RM * dec_in).abs())
                # state at the last event of the chunk
                t_end = tc[:, -1:]
                wj = torch.exp(-mu[None, None, :] * (t_end - tc)[..., None]).to(torch.complex64)  # (B,n,H)
                dec_s = torch.exp(-mu[None, :] * (t_end - t_prev)).to(torch.complex64)            # (B,H)
                So = dec_s[..., None, None] * So + torch.einsum("bjm,bjh,bjhr->bhmr", wc.conj(), wj, vc)
                if self.copy_out:
                    Ko = dec_s[..., None] * Ko + torch.einsum("bjm,bjh->bhm", wc.conj(), wj)
                t_prev = t_end
            ro = torch.cat(ro, 1)
            r = r + ow[o] * ro
            if self.copy_out:
                rc = rc + self.copy_gain[o] * ro
                kms.append(torch.cat(kmo, 1))                                   # (B,T,H)
                K_new.append(Ko)
            S_new.append(So); kl_new.append(k[:, -1])
        new = dict(S=torch.stack(S_new), klast=torch.stack(kl_new), hist=Pf[:, -nh:] if nh else st["hist"])
        if self.copy_out:
            new["Km"] = torch.stack(K_new)
        r = r.reshape(B, T, R)
        out = torch.cat([r.real, r.imag], -1)
        cp = None
        if self.copy_out:
            rc = rc.reshape(B, T, R)
            km = torch.cat(kms, -1) if H > 1 else torch.stack([k_[..., 0] for k_ in kms], -1)
            cp = (torch.cat([rc.real, rc.imag], -1), km.float())
        return out, cp, new

    # ------------------------------------------------------------------ whole machine on a segment
    def forward_seq(self, x, s, dt, q, t_in=None, t_out=None, state=None):
        """features h (B,T,D), anticipation features ha, and the state after the segment"""
        B, T = x.shape
        st = self.init_state(B) if state is None else state
        c, ph = self.code(x, s)
        r, cp, new = self.memory_seq(x, s, ph, dt, st)
        e = c + self.mem_beta[s][..., None] * r * float(self.A.mean())
        if self.clock and t_in is not None:
            e = e + self.clock_code(t_in) @ self.clock_in.T + self.clock_code(t_out) @ self.clock_out.T
        x1, x2 = e[..., : self.R], e[..., self.R:]
        convs = []
        for i, (F, G, P) in enumerate(zip(self.F, self.G, self.P)):
            f_, s1 = F.seq(x2, dt, q, st["conv"][2 * i]); x1 = x1 + f_
            g_, s2 = G.seq(x1, dt, q, st["conv"][2 * i + 1]); x2 = x2 + g_
            x1, x2 = P(x1, x2)
            convs += [s1, s2]
        h = self.features(torch.cat([x1, x2], -1))
        if self.seasonal and t_in is not None and bool(torch.isfinite(t_in).any()):
            assert state is None, "seasonal memory with a carried state: not implemented (text has no clock)"
            h = h + self.sea_gain * self.seasonal_read(self.phases(x, s), t_in, t_out)
        if self.copy_out:
            h = self.copy_features(h, *cp)
        new["conv"] = convs
        ha = None
        if self.anticipate:
            z = torch.zeros_like(dt)
            a1, a2 = e[..., : self.R], e[..., self.R:]
            fa, sa1 = self.AF.seq(a2, dt, z, st["aconv"][0]); a1 = a1 + fa
            ga, sa2 = self.AG.seq(a1, dt, z, st["aconv"][1]); a2 = a2 + ga
            ha = rms(torch.cat([a1, a2], -1)) * self.again
            new["aconv"] = [sa1, sa2]
        else:
            new["aconv"] = []
        new["started"] = True
        return h, ha, new

    def forward_all(self, x, s, dt, q, wg=None, t_in=None, t_out=None):
        assert wg is None
        h, ha, _ = self.forward_seq(x, s, dt, q, t_in, t_out)
        return h, ha

    def forward(self, x, s, dt, q, wg=None, t_in=None, t_out=None):
        return self.forward_all(x, s, dt, q, wg, t_in, t_out)[0]
