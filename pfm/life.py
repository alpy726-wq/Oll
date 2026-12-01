"""Life: the one model living on a stream. Every ability of Oll in one object that runs for as long as data arrives.

  read_text(...)   predicts every byte before it sees it (surprise, prequential), then writes it: the state is carried,
                   the phase memory is written once (one-shot), nothing is ever re-read
  read_events(...) the same for sensor streams with real, irregular time (values, stream ids, gaps, absolute times)
  learn            optionally, after each read, one online step on the phase adapter (dynamic evaluation): the weights
                   keep improving while living; the base weights are never touched, so the base model is restorable
  generate(...)    answers / continues from the current state; by default the life itself is left unchanged
  forget(span)     removes exactly what a span wrote into the long-term phase memory (Prop. 1 unbinding), however long
                   ago it was read: the memory then equals a memory that never stored the span. Short-term states
                   (oscillators, phase attention; half-lives up to ~1k events) still hold fading traces for a while.
  adapters         keep, switch and drop per-domain adapters; none of them overwrites another

Text is read eagerly (every byte enters the state at once; the next byte is always asked one step ahead). Sensor
events are read one event behind: the prediction of an event needs the time until it arrives, which is known only when
it arrives, so the newest event enters the state together with the next read."""
import math
import torch

from .oll import Oll


class Life:
    def __init__(self, model: Oll, lr=3e-4, learn=False, text_stream=None, replay_bytes=1 << 20):
        self.m = model.eval()
        self.dev = next(model.parameters()).device
        self.base = model.phase_state()                       # the base phase parameters (adapter = difference)
        self.lr, self.learn = lr, learn
        self.opt = torch.optim.AdamW(self.m.phase_parameters(), lr=lr, weight_decay=0.0)
        self.state = model.init_state(1)
        self.h_last = None                                    # text: features of the last byte read (ask the next one)
        self.pending = None                                   # sensors: the newest event, not yet in the state
        self.clock = 0.0                                      # elapsed time in the state (stream units)
        self.spans = {}                                       # span name -> (memory delta, clock at its end)
        self.adapters = {}
        from .realworld import SID
        self.TXT = SID["text"] if text_stream is None else text_stream
        self.log = []
        self.replay, self.replay_cap = [], replay_bytes        # recent text (name, bytes) for consolidation in sleep()

    def _step_learning(self, loss, learn):
        if learn and loss is not None and loss.requires_grad:
            self.m.train()
            self.opt.zero_grad(); loss.backward(); self.opt.step()
            self.m.eval()

    # ------------------------------------------------------------------ text
    def read_text(self, text, learn=None, span=None):
        """returns the surprise (bits) of every byte before it was seen (the first byte of a life has none)"""
        learn = self.learn if learn is None else learn
        b = list(text.encode("utf-8")) if isinstance(text, str) else list(text)
        x = torch.tensor([b], dtype=torch.float64, device=self.dev)
        s = torch.full(x.shape, self.TXT, device=self.dev)
        one = torch.ones(x.shape, device=self.dev)
        nan = torch.full(x.shape, float("nan"), dtype=torch.float64, device=self.dev)
        before = self.state
        with torch.set_grad_enabled(learn):
            h, _, new = self.m.forward_seq(x, s, one, one, nan, nan, self.state)
            l_in = self.m.nll(h[:, :-1], s[:, 1:], x[:, 1:])[0] if x.shape[1] > 1 else None
        sur = []
        if self.h_last is not None:
            with torch.no_grad():
                sur.append(-self.m.symbol_logp(self.h_last, self.TXT)[0, b[0]].float().cpu()[None])
        if l_in is not None:
            sur.append(l_in.detach().cpu())
        self._step_learning(l_in.mean() if l_in is not None else None, learn)
        if span is not None:
            delta, _ = self.m.memory_delta(x, s, one, before, nan, nan)
            self.spans[span] = (delta, self.clock + x.shape[1])
        self.replay.append((span, bytes(b)))
        while sum(len(r[1]) for r in self.replay) > self.replay_cap and len(self.replay) > 1:
            self.replay.pop(0)
        self.state = Oll.detach_state(new)
        self.h_last = h[:, -1].detach()
        self.clock += x.shape[1]
        out = torch.cat(sur) / math.log(2) if sur else torch.zeros(0)
        self.log.append(dict(bytes=len(b), bits_per_byte=float(out.mean()) if len(out) else float("nan"), learned=learn))
        return out

    @torch.no_grad()
    def recall(self, prompt, n=100, stop="\n", min_order=8):
        """explicit recall: every byte of the answer is read from the phase memory itself (Oll.memory_logits: the long,
        exact contexts of the slow memory), not guessed by the weights. Measured on a trained proxy: 59 of 60 real facts
        read once (runs/pretrain/oll/MEMORY_DECISION.md). The life is left unchanged."""
        saved = (self.state, self.h_last, self.clock, dict(self.spans), self.log[:], list(self.replay))
        try:
            self.read_text(prompt, learn=False)
            out = []
            for _ in range(n):
                b = int(self.m.memory_logits(self.state, self.TXT, min_order=min_order)[0].argmax())
                out.append(b)
                if stop is not None and bytes(out).endswith(stop.encode("utf-8")):
                    break
                self.read_text(bytes([b]), learn=False)
            txt = bytes(out).decode("utf-8", errors="replace")
            return txt[:-len(stop)] if stop and txt.endswith(stop) else txt
        finally:
            self.state, self.h_last, self.clock, self.spans, self.log, self.replay = saved

    @torch.no_grad()
    def generate(self, prompt="", n=200, temperature=0.0, stop=None, commit=False, seed=0):
        """continue from the current life (prompt first); temperature 0 = greedy. commit=False leaves the life as it was."""
        saved = (self.state, self.h_last, self.clock, dict(self.spans), self.log[:])
        if prompt:
            self.read_text(prompt, learn=False)
        g = torch.Generator().manual_seed(seed)
        out = []
        for _ in range(n):
            lp = self.m.symbol_logp(self.h_last, self.TXT)[0].float().cpu()
            b = int(lp.argmax()) if temperature <= 0 else int(torch.multinomial(torch.softmax(lp / temperature, -1), 1, generator=g))
            out.append(b)
            x = torch.tensor([float(b)], dtype=torch.float64, device=self.dev)
            one = torch.ones(1, device=self.dev); nan = torch.full((1,), float("nan"), dtype=torch.float64, device=self.dev)
            h, self.state = self.m.step(x, torch.full((1,), self.TXT, device=self.dev), one, one, self.state, t_in=nan, t_out=nan)
            self.h_last = h; self.clock += 1
            if stop is not None and bytes(out).endswith(stop.encode("utf-8")):
                break
        txt = bytes(out).decode("utf-8", errors="replace")
        if not commit:
            self.state, self.h_last, self.clock, self.spans, self.log = saved
        return txt

    # ------------------------------------------------------------------ sensor events (real, irregular time)
    def read_events(self, x, s, dt, t=None, learn=None):
        """x values, s stream ids, dt gap before each event, t absolute time in hours (or None). Returns the surprise
        (nats) of each event that could be predicted (every event after the first of the life)."""
        learn = self.learn if learn is None else learn
        f = lambda v, dt_=torch.float64: torch.as_tensor(v, dtype=dt_, device=self.dev).reshape(1, -1)
        x, dt = f(x), f(dt, torch.float32)
        s = torch.as_tensor(s, device=self.dev).reshape(1, -1).long() if not isinstance(s, int) else torch.full(x.shape, s, device=self.dev)
        t = torch.full(x.shape, float("nan"), dtype=torch.float64, device=self.dev) if t is None else f(t)
        if self.pending is not None:
            px, ps, pd, pt = self.pending
            X, S, D, TT = torch.cat([px, x], 1), torch.cat([ps, s], 1), torch.cat([pd, dt], 1), torch.cat([pt, t], 1)
        else:
            X, S, D, TT = x, s, dt, t
        self.pending = (X[:, -1:], S[:, -1:], D[:, -1:], TT[:, -1:])
        if X.shape[1] < 2:
            return torch.zeros(0)
        with torch.set_grad_enabled(learn):
            h, _, new = self.m.forward_seq(X[:, :-1], S[:, :-1], D[:, :-1], D[:, 1:], TT[:, :-1], TT[:, 1:], self.state)
            l = self.m.nll(h, S[:, 1:], X[:, 1:])[0]
        self._step_learning(l.mean(), learn)
        self.state = Oll.detach_state(new)
        self.clock += float(D[:, :-1].sum())
        self.log.append(dict(events=int(X.shape[1] - 1), nats=float(l.mean()), learned=learn))
        return l.detach().cpu()

    # ------------------------------------------------------------------ forgetting
    def forget(self, span):
        """exactly remove what this span wrote into the memory (the rest of the memory is untouched); it is also
        removed from the replay buffer, so sleep() will never consolidate it into the weights"""
        delta, end = self.spans.pop(span)
        self.state = self.m.erase(self.state, delta, self.clock - end)
        self.replay = [r for r in self.replay if r[0] != span]

    # ------------------------------------------------------------------ sleep: consolidation into the adapter
    def sleep(self, steps=50, T=256, B=8, seed=0):
        """replays windows of what was read recently and trains the phase adapter on them (the memory fades; what was
        consolidated stays in the weights). Returns the mean surprise (bits/byte) on the replayed text before / after."""
        import numpy as np
        if not self.replay:
            return None
        rng = np.random.default_rng(seed)
        data = b"".join(r[1] for r in self.replay)
        T = min(T, len(data) - 1)
        if T < 16:
            return None
        TXT = self.TXT

        def batch():
            st = rng.integers(0, len(data) - T, B)
            X = torch.tensor([list(data[s0:s0 + T + 1]) for s0 in st], dtype=torch.float64, device=self.dev)
            return X[:, :-1], X[:, 1:]

        def loss(x, y):
            s = torch.full(x.shape, TXT, device=self.dev); one = torch.ones(x.shape, device=self.dev)
            nan = torch.full(x.shape, float("nan"), dtype=torch.float64, device=self.dev)
            h, _, _ = self.m.forward_seq(x, s, one, one, nan, nan, None, None, False)
            return self.m.nll(h, s, y)[:, 8:].mean()
        probe = [batch() for _ in range(4)]
        with torch.no_grad():
            before = float(sum(loss(*b) for b in probe) / len(probe)) / math.log(2)
        self.m.train()
        for _ in range(steps):
            l = loss(*batch())
            self.opt.zero_grad(); l.backward(); self.opt.step()
        self.m.eval()
        with torch.no_grad():
            after = float(sum(loss(*b) for b in probe) / len(probe)) / math.log(2)
        return before, after

    # ------------------------------------------------------------------ persistence
    def save(self, path):
        torch.save(dict(state=self.state, h_last=self.h_last, pending=self.pending, clock=self.clock, spans=self.spans,
                        adapters=self.adapters, phase=self.m.phase_state(), replay=self.replay, log=self.log[-1000:],
                        opt=self.opt.state_dict()), path)

    def load(self, path):
        d = torch.load(path, map_location=self.dev, weights_only=False)
        self.state, self.h_last, self.pending, self.clock = d["state"], d["h_last"], d["pending"], d["clock"]
        self.spans, self.adapters, self.replay, self.log = d["spans"], d["adapters"], d["replay"], d["log"]
        self.m.load_state_dict(d["phase"], strict=False)
        self.opt = torch.optim.AdamW(self.m.phase_parameters(), lr=self.lr, weight_decay=0.0)
        try:
            self.opt.load_state_dict(d["opt"])
        except Exception:
            pass

    # ------------------------------------------------------------------ adapters
    def adapter(self):
        """the current adapter: what living has added to the base phase parameters"""
        cur = self.m.phase_state()
        return {k: cur[k] - self.base[k] for k in cur}

    def keep_adapter(self, name):
        self.adapters[name] = self.adapter()

    def use_adapter(self, name=None):
        """switch to a kept adapter (None = the base model exactly)"""
        sd = {k: v.clone() for k, v in self.base.items()}
        if name is not None:
            for k, v in self.adapters[name].items():
                sd[k] = sd[k] + v
        self.m.load_state_dict(sd, strict=False)
        self.opt = torch.optim.AdamW(self.m.phase_parameters(), lr=self.lr, weight_decay=0.0)

    def snapshot(self):
        return dict(state=self.state, h_last=self.h_last, pending=self.pending, clock=self.clock, phase=self.m.phase_state())

    def restore(self, snap):
        self.state, self.h_last, self.pending, self.clock = snap["state"], snap["h_last"], snap["pending"], snap["clock"]
        self.m.load_state_dict(snap["phase"], strict=False)
