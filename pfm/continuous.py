"""Section 5 of the paper, implemented.

5.1  PhaseDensityHead:  q(x|h) = |s(x)|^2 / Z(h),  s(x) = <b(x), h>,  Z in closed form (pairwise sinc terms).
5.2  CTConv: kernel = sum of complex exponentials, state advanced by arbitrary dt (irregular sampling).
Baseline heads (Gaussian, mixture of Gaussians) for comparison.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .basis import PrimeBasis
from .model import RevBlock, Branch, PhaseFilter, Spectral, rms


# ----------------------------------------------------------------------------- 5.1
class PhaseDensityHead(nn.Module):
    def __init__(self, basis: PrimeBasis, a: float, c: float):
        super().__init__()
        self.basis, self.a, self.c = basis, a, c
        f, A = basis.f64, basis.A.double()
        d = f[:, None] - f[None, :]
        # I(D) = int_a^c exp(-2 pi i x D) dx
        with torch.no_grad():
            I = torch.where(d.abs() < 1e-12, torch.full_like(d, c - a).to(torch.complex128),
                            (torch.exp(-2j * math.pi * c * d) - torch.exp(-2j * math.pi * a * d)) / (-2j * math.pi * d + (d.abs() < 1e-12)))
        self.register_buffer("G", (A[:, None] * A[None, :]) * I, persistent=False)
        self.log_scale = nn.Parameter(torch.tensor(0.0))

    def coeffs(self, h):
        R = self.basis.R
        return torch.complex(h[..., :R], h[..., R:]).to(torch.complex128) * self.log_scale.exp()

    def amp(self, cf, x):
        """s(x) = sum_k c_k A_k exp(-2 pi i x f_k)."""
        return (cf * self.basis.complex(x).to(torch.complex128).conj()).sum(-1)

    def Z(self, cf):
        return torch.einsum("...k,kl,...l->...", cf, self.G, cf.conj()).real

    def nll(self, h, x):
        cf = self.coeffs(h)
        Z = self.Z(cf)
        s2 = self.amp(cf, x).abs() ** 2
        return (-(s2 + 1e-9 * Z / (self.c - self.a)).log() + Z.log()).float()

    def density_grid(self, h, n=2001):
        cf = self.coeffs(h)
        xs = torch.linspace(self.a, self.c, n, dtype=torch.float64)
        s2 = self.amp(cf.unsqueeze(-2), xs).abs() ** 2  # (..., n)
        return xs, s2 / self.Z(cf).unsqueeze(-1), s2


    def pdf_grid(self, h, xs):
        cf = self.coeffs(h)
        return (self.amp(cf.unsqueeze(-2), xs).abs() ** 2 / self.Z(cf).unsqueeze(-1)).float()


class GaussianHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, 2)

    def nll(self, h, x):
        mu, ls = self.lin(h).unbind(-1)
        ls = ls.clamp(-7, 5)
        return 0.5 * ((x.float() - mu) / ls.exp()) ** 2 + ls + 0.5 * math.log(2 * math.pi)

    def pdf_grid(self, h, xs):
        return (-self.nll(h.unsqueeze(-2), xs.float())).exp()


class MDNHead(nn.Module):
    def __init__(self, d, M=5):
        super().__init__()
        self.M = M
        self.lin = nn.Linear(d, 3 * M)

    def nll(self, h, x):
        lw, mu, ls = self.lin(h).chunk(3, -1)
        ls = ls.clamp(-7, 5)
        lp = -0.5 * ((x.float().unsqueeze(-1) - mu) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)
        return -torch.logsumexp(lp + torch.log_softmax(lw, -1), -1)

    def pdf_grid(self, h, xs):
        return (-self.nll(h.unsqueeze(-2), xs.float())).exp()


# ----------------------------------------------------------------------------- 5.2
DT_MAX = 18.0  # gaps longer than this (in the stream's time unit) are treated as 18: with lambda <= 4 the fastest
               # modes are fully decayed by then, and it keeps the chunked scan exactly representable in complex128


class CTConv(nn.Module):
    """kappa(t) = Re sum_m c_m exp((-lambda_m + i omega_m) t) per channel.
    State s_t = exp(a dt_t) s_{t-1} + u_t (a = -lambda + i omega); read-out at query time t+q: Re sum_m c_m exp(a q) s_t.
    Memory O(C*M) at any length, and any dt / any query offset q."""

    def __init__(self, C, M=8):
        super().__init__()
        self.log_lam = nn.Parameter(torch.linspace(math.log(0.02), math.log(2.0), M).repeat(C, 1))
        self.omega = nn.Parameter(torch.linspace(0, math.pi, M).repeat(C, 1))
        cr = torch.randn(C, M) * 0.1
        cr[:, 0] += 1.0
        self.c_re = nn.Parameter(cr)
        self.c_im = nn.Parameter(torch.zeros(C, M))
        self.qmax = DT_MAX  # largest query offset; a query-only read-out (no state update) may look much further

    def forward(self, u, dt, q=None):
        """Exact for any clock. Rows whose clock is regular (constant dt and q) share time-invariant kernels and go
        through FFT convolution, grouped by (dt, q); only rows with irregular clocks use the recurrence scan, which is
        recomputed in the backward pass (activation checkpointing) instead of being stored."""
        dt = dt.clamp(max=DT_MAX)
        q = q.clamp(max=self.qmax) if q is not None else torch.zeros_like(dt)
        regular = (dt == dt[:, :1]).all(1) & (q == q[:, :1]).all(1)
        out = torch.empty_like(u)
        if bool(regular.any()):
            from .model import fft_causal_conv
            a, cc = self.a_cc()
            T = u.shape[1]
            j = torch.arange(T, dtype=torch.float32, device=u.device)
            pairs = torch.stack([dt[:, 0], q[:, 0]], 1)
            uniq, inv = torch.unique(pairs[regular], dim=0, return_inverse=True)
            rows = torch.nonzero(regular).squeeze(1)
            for g in range(uniq.shape[0]):
                d0, q0 = uniq[g, 0].float(), uniq[g, 1].float()
                k = (cc * torch.exp(q0 * a))[:, None, :] * torch.exp(a[:, None, :] * (d0 * j)[None, :, None])
                sel = rows[inv == g]
                out[sel] = fft_causal_conv(u[sel], k.sum(-1).real).to(out.dtype)
        if bool((~regular).any()):
            sel = torch.nonzero(~regular).squeeze(1)
            if self.CHECKPOINT and torch.is_grad_enabled() and u.requires_grad:
                from torch.utils.checkpoint import checkpoint
                out[sel] = checkpoint(self._scan_rows, u[sel], dt[sel], q[sel], use_reentrant=False).to(out.dtype)
            else:
                out[sel] = self._scan_rows(u[sel], dt[sel], q[sel]).to(out.dtype)
        return out

    CHECKPOINT = True  # recompute the irregular-clock scan in backward instead of storing it (memory for time)
    FAST_SCAN = False  # (off: forward exact to 1e-6 but gradients lose ~7% in float32) float32 real-arithmetic scan with time-adaptive chunks (exact up to float32 rounding)

    def _scan_rows(self, u, dt, q):
        a, cc = self.a_cc()
        ccq = cc * torch.exp(q[..., None, None].float() * a)
        if self.FAST_SCAN:
            return self.scan_fast(u, dt, a, ccq)
        if self.ASSOC_SCAN and u.is_cuda:
            return self.scan_assoc(u, dt, a, ccq)
        return self.scan(u, dt, a, ccq)

    ASSOC_SCAN = True  # on GPU: log-depth parallel scan in complex64, the same recurrence (and precision) as step().
    # On CPU the chunked complex128 scan is faster (0.23 s vs 0.41 s fwd+bwd at B16 T128 C192), so it stays there.

    @staticmethod
    def scan_assoc(u, dt, a, cc):
        """s_t = e^{a dt_t} s_{t-1} + u_t by recursive doubling (Hillis-Steele): log2(T) elementwise passes, every factor
        |e^{a dt}| <= 1 so nothing grows; same arithmetic as step(), which is what inference runs."""
        A = torch.exp(dt[..., None, None].float() * a)  # (B,T,C,M)
        s = u[..., None].float() * torch.ones_like(A)
        T, d = u.shape[1], 1
        while d < T:
            s = torch.cat([s[:, :d], s[:, d:] + A[:, d:] * s[:, :-d]], 1)
            if 2 * d < T:
                A = torch.cat([A[:, :d], A[:, d:] * A[:, :-d]], 1)
            d *= 2
        return (s * cc).sum(-1).real

    def scan_fast(self, u, dt, a, cc, bound=60.0):
        """same recurrence as scan(), in float32 real arithmetic. Chunks end where the elapsed time inside the chunk
        times the fastest decay would exceed `bound` (so every exponential stays below e^60, far from float32 overflow);
        within a chunk: s_t = e^{a c_t} (s_prev + sum_{j<=t} e^{-a c_j} u_j)."""
        B, T, C = u.shape
        lam = (-a.real).float()  # (C,M) decay rates > 0
        om = a.imag.float()
        lmax = float(lam.detach().max())
        cum = dt.double().cumsum(1)  # (B,T)
        # chunk boundaries from the actual elapsed time (one host sync, on a (T,) vector)
        bounds, start = [0], 0
        cmax = cum.max(0).values.cpu().numpy(); cmin_prev = np.concatenate([[0.0], cum.min(0).values.cpu().numpy()[:-1]])
        for t in range(1, T):
            if (cmax[t] - cmin_prev[start]) * lmax > bound or t - start >= 256:
                bounds.append(t); start = t
        bounds.append(T)
        sr = torch.zeros(B, C, a.shape[1], device=u.device); si = torch.zeros_like(sr)
        ccr, cci = cc.real.float(), cc.imag.float()
        ys = []
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            c = (cum[:, b0:b1] - (cum[:, b0 - 1:b0] if b0 > 0 else 0.0)).float()[..., None, None]  # (B,n,1,1) time from chunk start - dt0
            g = torch.exp(lam * c)                     # e^{+lam c}
            ph = om * c
            cs, sn = torch.cos(ph), torch.sin(ph)
            uc = u[:, b0:b1, :, None].float()
            # e^{-a c} u = e^{lam c} (cos(om c) - i sin(om c)) u
            ar = torch.cumsum(g * cs * uc, 1); ai = torch.cumsum(-g * sn * uc, 1)
            ar = ar + sr[:, None]; ai = ai + si[:, None]
            # s = e^{a c} (acc) = e^{-lam c} (cos + i sin)(ar + i ai)
            e = 1.0 / g
            rr = e * (cs * ar - sn * ai); ri = e * (sn * ar + cs * ai)
            cr, ci = (ccr[:, b0:b1], cci[:, b0:b1]) if ccr.dim() == 4 else (ccr, cci)
            ys.append((rr * cr - ri * ci).sum(-1))
            sr, si = rr[:, -1], ri[:, -1]
        return torch.cat(ys, 1)

    def scan(self, u, dt, a, cc, chunk=None):
        """Chunked exact scan (log-space within a chunk):
        s_t = e^{a c_t} (s_prev + sum_{j<=t} e^{-a c_j} u_j),  c = cumulative dt inside the chunk."""
        B, T, C = u.shape
        if chunk is None:  # largest chunk whose exponents stay below e^600 (lambda <= 4): n * max_dt * 4 <= 600
            chunk = int(max(1, min(T, 150.0 / max(float(dt.max()), 1e-6))))
        s = torch.zeros(B, C, a.shape[1], dtype=torch.complex128, device=u.device)
        a64 = a.to(torch.complex128)
        ys = []
        for st in range(0, T, chunk):  # complex128 inside the chunk: |exp(-a c)| <= e^600
            uc, ccc = u[:, st:st + chunk], cc[:, st:st + chunk]
            c = dt[:, st:st + chunk].double().cumsum(1)[..., None, None]  # (B,n,1,1)
            # e^{-a c} and e^{a c} from one real exp, cos and sin (a = -lam + i om): half the work of two complex exps
            lc, oc = -a64.real * c, a64.imag * c
            E, cs, sn = torch.exp(lc), torch.cos(oc), torch.sin(oc)
            acc = torch.cumsum(torch.complex(E * cs, -E * sn) * uc[..., None].double(), 1)  # (B,n,C,M)
            sc = torch.complex(cs / E, sn / E) * (acc + s[:, None])
            ys.append((sc.to(torch.complex64) * ccc).sum(-1).real)
            s = sc[:, -1]
        return torch.cat(ys, 1)

    def a_cc(self):
        return torch.complex(-self.log_lam.clamp(max=math.log(4.0)).exp(), self.omega), torch.complex(self.c_re, self.c_im)

    def step(self, u, dt, q, s):
        """one sample: u (B,C), dt (B,), q (B,), state s (B,C,M) -> y (B,C), new state.  O(C*M) memory."""
        a, cc = self.a_cc()
        dt, q = dt.clamp(max=DT_MAX), q.clamp(max=self.qmax)
        s = torch.exp(dt[:, None, None].float() * a) * s + u[..., None]
        return (s * cc * torch.exp(q[:, None, None].float() * a)).sum(-1).real, s

    def scan_reference(self, u, dt, a, cc):
        s = torch.zeros(u.shape[0], u.shape[2], a.shape[1], dtype=torch.complex64)
        decay = torch.exp(dt[..., None, None].float() * a)
        ys = []
        for t in range(u.shape[1]):
            s = decay[:, t] * s + u[:, t, :, None]
            ys.append((s * cc[:, t]).sum(-1).real)
        return torch.stack(ys, 1)


class CTBranch(Branch):
    def __init__(self, C, seed, M=8):
        nn.Module.__init__(self)
        self.conv = CTConv(C, M)
        self.phase = PhaseFilter(C)
        self.W = Spectral(C, seed)
        self.alpha = nn.Parameter(torch.zeros(C))

    def forward(self, x, dt, q=None):
        n = rms(x)
        return self.mix(n, self.conv(n, dt, q))

    def step(self, x, dt, q, s):
        n = rms(x)
        y, s = self.conv.step(n, dt, q, s)
        return self.mix(n, y), s


class CTSeqModel(nn.Module):
    """Continuous input (prime basis), continuous time (CTConv), continuous output (selectable head).
    Task: given (x_i, dt_i) for i<=t and the gap q_t to the next sample, predict x_{t+1}.
    mode 'ct'      : true dt drives the state, the read-out is advanced by q_t (paper 5.2)
    mode 'fixed'   : dt := 1, timestamps and gap ignored (what a fixed-step model sees)
    mode 'fixed+dt': dt := 1, but b(dt_i) and b(q_t) are added to the input (timestamps as features)"""

    def __init__(self, R=128, L=4, M=4, mode="ct", head="phase", window=(-2.0, 10.0), family="sqrt_p", seed=0, scale=8.0):
        super().__init__()
        self.R, self.mode = R, mode
        self.basis = PrimeBasis(R, family, scale=scale)
        self.F = nn.ModuleList([CTBranch(R, 2 * (seed * 100 + i), M) for i in range(L)])
        self.G = nn.ModuleList([CTBranch(R, 2 * (seed * 100 + i) + 1, M) for i in range(L)])
        self.gain = nn.Parameter(torch.ones(2 * R))
        self.head = {"phase": lambda: PhaseDensityHead(self.basis, *window),
                     "gauss": lambda: GaussianHead(2 * R), "mdn": lambda: MDNHead(2 * R)}[head]()

    def trunk(self, x, dt, q):
        e = self.basis(x)
        if self.mode == "fixed+dt":
            e = e + self.basis(dt * 3.0 + 500.0) + self.basis(q * 3.0 + 1000.0)
        if self.mode != "ct":
            dt, q = torch.ones_like(dt), None
        x1, x2 = e[..., : self.R], e[..., self.R:]
        for F, G in zip(self.F, self.G):
            x1 = x1 + F(x2, dt, q)
            x2 = x2 + G(x1, dt, q)
        return rms(torch.cat([x1, x2], -1)) * self.gain

    def nll(self, x, dt, q, y):
        return self.head.nll(self.trunk(x, dt, q), y)

    # ---- streaming (mode 'ct'): constant memory, one sample at a time ------------
    def init_state(self, B):
        M = self.F[0].conv.c_re.shape[1]
        return [torch.zeros(B, self.R, M, dtype=torch.complex64) for _ in range(2 * len(self.F))]

    def step(self, x, dt, q, state):
        assert self.mode == "ct"
        e = self.basis(x)
        x1, x2 = e[..., : self.R], e[..., self.R:]
        new = []
        for i, (F, G) in enumerate(zip(self.F, self.G)):
            f, s1 = F.step(x2, dt, q, state[2 * i]); x1 = x1 + f
            g, s2 = G.step(x1, dt, q, state[2 * i + 1]); x2 = x2 + g
            new += [s1, s2]
        return rms(torch.cat([x1, x2], -1)) * self.gain, new
