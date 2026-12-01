"""Life: the one model living on a stream (pfm/life.py)."""
import numpy as np
import torch
from pfm.oll import Oll
from pfm.life import Life
from pfm.realworld import STREAMS_REAL, SID, RealData, make_batch

KW = dict(R=32, L=2, M=4, RM=128, mem_heads=2, attn_every=2, mlp=1)
TEXT = "The river rose in spring. Paris is the capital of France. The river fell in autumn, and the town was quiet."


def model(seed=0):
    torch.manual_seed(seed)
    m = Oll(STREAMS_REAL, chunk=16, **KW)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    return m.eval()


def close(a, b, tol=2e-4):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return float((a - b).abs().max()) <= tol * (1 + float(b.abs().max()))


def test_reading_in_pieces_equals_reading_at_once():
    m = model()
    one, parts = Life(m), Life(m)
    s1 = one.read_text(TEXT)
    s2 = torch.cat([parts.read_text(TEXT[:17]), parts.read_text(TEXT[17:18]), parts.read_text(TEXT[18:])])
    assert len(s1) == len(TEXT) - 1 and len(s2) == len(s1)
    assert close(s2, s1)
    assert close(torch.view_as_real(parts.state["S"]), torch.view_as_real(one.state["S"]))


def test_forget_is_exact():
    m = model(1)
    life = Life(m)
    pre, span, post = TEXT[:20], TEXT[20:58], TEXT[58:]
    life.read_text(pre); life.read_text(span, span="fact"); life.read_text(post)
    life.forget("fact")
    x = torch.tensor([list((pre + span + post).encode())], dtype=torch.float64)
    s = torch.full(x.shape, SID["text"]); one = torch.ones(x.shape); nan = torch.full(x.shape, float("nan"), dtype=torch.float64)
    wg = torch.ones(x.shape); wg[:, len(pre):len(pre) + len(span)] = 0.0
    with torch.no_grad():
        _, _, never = m.forward_seq(x, s, one, one, nan, nan, None, wg)
    assert close(torch.view_as_real(life.state["S"]), torch.view_as_real(never["S"]), 1e-4)
    assert close(torch.view_as_real(life.state["Km"]), torch.view_as_real(never["Km"]), 1e-4)


def test_generation_leaves_the_life_unchanged_unless_committed():
    m = model(2)
    life = Life(m)
    life.read_text(TEXT)
    S0, c0 = life.state["S"].clone(), life.clock
    out = life.generate("The river", n=12)
    assert len(out) > 0 and torch.equal(life.state["S"], S0) and life.clock == c0
    life.generate("The river", n=12, commit=True)
    assert not torch.equal(life.state["S"], S0)


def test_learning_while_living_and_adapters():
    m = model(3)
    life = Life(m, lr=3e-3, learn=True)
    first = life.read_text(TEXT).mean()
    for _ in range(4):
        last = life.read_text(TEXT).mean()
    assert last < first                                     # it learned the paragraph it keeps reading
    base = {k: v.clone() for k, v in life.base.items()}
    life.keep_adapter("river")
    assert any(float(v.abs().max()) > 0 for v in life.adapters["river"].values())
    life.use_adapter(None)
    now = m.phase_state()
    assert all(torch.equal(now[k], base[k]) for k in base)     # the base model, exactly
    life.use_adapter("river")
    now = m.phase_state()
    assert all(torch.allclose(now[k], base[k] + life.adapters["river"][k]) for k in base)


def test_sensor_events_in_pieces_equal_at_once():
    m = model(4)
    b = make_batch(RealData("val"), np.random.default_rng(0), 1, 40, ["weather"])
    x, s, dt, t = b["x"][0], b["s"][0], b["dt"][0], b["t_in"][0]
    a, c = Life(m), Life(m)
    s1 = a.read_events(x, s, dt, t)
    s2 = torch.cat([c.read_events(x[:15], s[:15], dt[:15], t[:15]), c.read_events(x[15:], s[15:], dt[15:], t[15:])])
    assert len(s1) == 39 and close(s2, s1)


def test_sleep_consolidates_and_forgotten_text_is_not_replayed(tmp_path):
    m = model(5)
    life = Life(m, lr=3e-3)
    life.read_text(TEXT); life.read_text("A secret line that must be forgotten.", span="secret")
    life.forget("secret")
    assert all(b"secret" not in r[1] for r in life.replay)
    before, after = life.sleep(steps=20, T=64, B=4)
    assert after < before                                   # what it read is now (partly) in the adapter weights
    life.save(tmp_path / "life.pt")
    other = Life(model(5)); other.load(tmp_path / "life.pt")
    assert torch.equal(other.state["S"], life.state["S"]) and other.clock == life.clock
    now, saved = other.m.phase_state(), life.m.phase_state()
    assert all(torch.equal(now[k], saved[k]) for k in saved)


def test_recall_mode_leaves_the_model_and_the_life_unchanged():
    m = model(6)
    life = Life(m)
    life.read_text(TEXT)
    g0, S0, c0 = m.gate_b.clone(), life.state["S"].clone(), life.clock
    out = life.recall("Paris is the", n=10)
    assert isinstance(out, str) and torch.equal(m.gate_b, g0) and torch.equal(life.state["S"], S0) and life.clock == c0


def test_recall_reads_back_what_was_read_once():
    torch.manual_seed(0)
    m = Oll(STREAMS_REAL, R=64, L=1, M=2, RM=2048, mem_heads=2, head_halflife=(1e6,), anchor=True,
            mem_orders=(1, 4, 8, 12, 16)).eval()
    life = Life(m)
    facts = [("Freedonia", "Marxville"), ("Sylvania", "Trentino"), ("Grand Fenwick", "Fenwick Castle")]
    life.read_text("".join(f"\n{c}:{k}" for c, k in facts) + "\n" + TEXT)
    assert [life.recall(f"\n{c}:") for c, _ in facts] == [k for _, k in facts]
