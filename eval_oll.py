"""Capabilities of ONE trained Oll checkpoint, claims C1-C3 and C5-C9 of CLAIMS.md, on held-out real data only.
(C4, data efficiency against a transformer, compares training curves: see report_oll.py; C10 is audit/verify_oll.py --ckpt.)
Run: python3 eval_oll.py --ckpt runs/.../model.pt --out runs/.../capabilities.json"""
import argparse, copy, json, math, os, time
import numpy as np
import torch

from pfm.oll import Oll
from pfm.one import Stream
from pfm.realworld import STREAMS_REAL, SID, ETT_VARS, RealData, make_batch, fixed_eval_set, squash
from pfm.ett_eval import load_ett

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", os.cpu_count() or 4)))
ap.add_argument("--only", default="", help="comma list of claims to run (default all)")
ap.add_argument("--adapt_steps", type=int, default=300)
ap.add_argument("--live_segments", type=int, default=160)
ap.add_argument("--RM_eval", type=int, default=0, help="run the memory at this width (it has no weights; 0 = as trained)")
a = ap.parse_args()
torch.set_num_threads(a.threads)
dev = a.device
ONLY = set(x for x in a.only.split(",") if x)
run = lambda c: not ONLY or c in ONLY

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
cfg = {k: v for k, v in ck["config"].items() if k != "streams"}
cfg["mem_orders"] = tuple(cfg["mem_orders"]); cfg["head_halflife"] = tuple(cfg.get("head_halflife", ()))
RM_trained = cfg["RM"]
if a.RM_eval:
    cfg["RM"] = a.RM_eval
streams = [Stream(n, k, scale=sc, window=tuple(w), n_symbols=ns) for n, k, sc, w, ns in ck["config"]["streams"]]
assert [s.name for s in streams[:len(STREAMS_REAL)]] == [s.name for s in STREAMS_REAL]  # SIDs of the v4 streams hold


def fresh():
    mm = Oll(streams, **cfg).to(dev)
    mm.load_state_dict(ck["model"]); mm.eval()
    return mm


m = fresh()
TXT = SID["text"]
RES = dict(ckpt=a.ckpt, config=cfg, RM_trained=RM_trained, RM_eval=cfg["RM"], params=sum(p.numel() for p in m.parameters()), train_curve_last=ck.get("curve", [{}])[-1])
OUTF = a.out


def save():
    json.dump(RES, open(OUTF, "w"), indent=1, ensure_ascii=False)


def todev(b):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


def nll_batch(model, b, st=None):
    h, _, new = model.forward_seq(b["x"], b["s"], b["dt"], b["q"], b["t_in"], b["t_out"], st, None, st is not None)
    return model.nll(h, b["s_out"], b["y"]), new


def text_b(arr, starts, T):
    X = torch.tensor(np.stack([np.asarray(arr[i:i + T + 1]) for i in starts]).astype(np.float64), device=dev)
    x = X[:, :-1]
    one = torch.ones(x.shape, device=dev); nan = torch.full(x.shape, float("nan"), dtype=torch.float64, device=dev)
    s = torch.full(x.shape, TXT, device=dev)
    return dict(x=x, s=s, dt=one, q=one, y=X[:, 1:], s_out=s, mask=torch.ones(x.shape, dtype=torch.bool, device=dev), t_in=nan, t_out=nan)


t0 = time.time()
# ------------------------------------------------------------------ C1 held-out prediction vs no-learning reference
if run("C1"):
    ref = json.load(open("runs/real/reference.json"))["test"]
    ev = fixed_eval_set("test")
    out = {}
    with torch.no_grad():
        for d, b in ev.items():
            l, _ = nll_batch(m, todev(b))
            v = float((l * b["mask"].to(dev)).sum() / b["mask"].sum())
            out[d] = v / math.log(2) if d == "text" else v
    better = {d: out[d] < ref[d] for d in out}
    RES["C1_heldout_vs_reference"] = dict(model=out, reference=ref, better=better, n_better=sum(better.values()), n=len(better),
                                          status="PASS" if sum(better.values()) >= 4 else "FAIL",
                                          units="nats per event (continuous), bits per byte (text); lower is better")
    print("C1", RES["C1_heldout_vs_reference"]["status"], out, flush=True); save()

# ------------------------------------------------------------------ C2 calibration (PIT, CRPS vs a no-learning Gaussian)
GRID = torch.linspace(-1.5, 1.5, 3001, dtype=torch.float64, device=dev)


def calib(b):
    with torch.no_grad():
        h, _, _ = m.forward_seq(b["x"], b["s"], b["dt"], b["q"], b["t_in"], b["t_out"], None, None, False)
    cont = m.is_cont[b["s_out"]]
    sel = b["mask"] & cont
    hh, so, y = h[sel], b["s_out"][sel], b["y"][sel]
    d = torch.empty(hh.shape[0], len(GRID), dtype=torch.float64, device=dev)
    for sid in so.unique().tolist():
        idx = (so == sid).nonzero().squeeze(1)
        for j in range(0, len(idx), 64):
            with torch.no_grad():
                d[idx[j:j + 64]] = m.density(hh[idx[j:j + 64]], sid, GRID).double()
    dx = float(GRID[1] - GRID[0])
    F = torch.cumsum(d, -1) * dx; integ = F[:, -1].clone(); F = F / F[:, -1:]
    k = torch.searchsorted(GRID.contiguous(), y.double().contiguous()).clamp(0, len(GRID) - 1)
    pit = F.gather(1, k[:, None]).squeeze(1).cpu().numpy()
    crps = (((F - (GRID[None, :] >= y.double()[:, None]).double()) ** 2).sum(-1) * dx).cpu().numpy()
    x = b["x"][sel].double().cpu().numpy(); yy = y.double().cpu().numpy()
    sd = max(np.std(yy - x), 1e-3)
    from math import erf, sqrt, pi
    z = (yy - x) / sd
    Phi = 0.5 * (1 + np.vectorize(erf)(z / sqrt(2))); phi = np.exp(-0.5 * z * z) / sqrt(2 * pi)
    crps_ref = sd * (z * (2 * Phi - 1) + 2 * phi - 1 / sqrt(pi))
    ps = np.sort(pit)
    return dict(n=int(len(pit)), pit_ks=float(np.max(np.abs(ps - np.arange(1, len(ps) + 1) / len(ps)))), crps=float(crps.mean()),
                crps_reference=float(crps_ref.mean()), density_integral_min_max=[float(integ.min()), float(integ.max())])


if run("C2"):
    ev = fixed_eval_set("test")
    c2 = {d: calib(todev(ev[d])) for d in ("weather", "grid", "market", "audio")}
    nb = sum(v["crps"] < v["crps_reference"] for v in c2.values())
    integ_ok = all(abs(v["density_integral_min_max"][0] - 1) < 2e-3 and abs(v["density_integral_min_max"][1] - 1) < 2e-3 for v in c2.values())
    RES["C2_calibration"] = dict(sets=c2, n_crps_better=nb, n=len(c2), densities_integrate_to_1=integ_ok,
                                 status="PASS" if nb >= len(c2) - 1 and integ_ok else "FAIL")
    print("C2", RES["C2_calibration"]["status"], {d: (round(v["crps"], 4), round(v["crps_reference"], 4)) for d, v in c2.items()}, flush=True); save()

# ------------------------------------------------------------------ C3 missing data
if run("C3"):
    ev = fixed_eval_set("test")

    def nll_drop(b, drop, seed=0):
        r = np.random.default_rng(seed)
        x, s, dt, ti = [v.cpu().numpy() for v in (b["x"], b["s"], b["dt"], b["t_in"])]
        t = np.cumsum(dt, 1); tot, cnt = 0.0, 0
        for i in range(x.shape[0]):
            keep = r.random(x.shape[1]) >= drop; keep[0] = True
            xi, si, tt, tai = x[i][keep], s[i][keep], t[i][keep], ti[i][keep]
            if len(xi) < 20:
                continue
            di = np.diff(tt, prepend=tt[0] - (tt[1] - tt[0]))
            X = torch.tensor(xi, device=dev)[None]; S = torch.tensor(si, device=dev)[None]
            D = torch.tensor(di, dtype=torch.float32, device=dev)[None]; TA = torch.tensor(tai, device=dev)[None]
            with torch.no_grad():
                h, _, _ = m.forward_seq(X[:, :-1], S[:, :-1], D[:, :-1], D[:, 1:], TA[:, :-1], TA[:, 1:], None, None, False)
                l = m.nll(h, S[:, 1:], X[:, 1:])[0, 8:]
            tot += float(l.sum()); cnt += l.numel()
        return tot / max(cnt, 1)

    c3 = {f"{int(p * 100)}%_removed": nll_drop(ev["weather"], p) for p in (0.0, 0.5, 0.75)}
    RES["C3_missing_data_weather"] = dict(nll_per_event=c3, status="PASS" if c3["75%_removed"] - c3["0%_removed"] < 1.0 else "FAIL")
    print("C3", RES["C3_missing_data_weather"]["status"], c3, flush=True); save()

# ------------------------------------------------------------------ C5 / C6 one reading of 243 real facts, then erase one
if run("C5") or run("C6"):
    facts = json.load(open("data/v4/facts.json"))
    lines = [f"\n{f['country']}:{f['capital']}" for f in facts]
    text = "".join(lines) + "\n"
    enc = lambda s_: torch.tensor(list(s_.encode("utf-8")), dtype=torch.float64, device=dev)[None]

    def feed(model, st, bts):
        x = bts; s = torch.full(x.shape, TXT, device=dev); one = torch.ones(x.shape, device=dev)
        nan = torch.full(x.shape, float("nan"), dtype=torch.float64, device=dev)
        with torch.no_grad():
            h, _, st = model.forward_seq(x, s, one, one, nan, nan, st)
        return h[:, -1], st

    def ask(model, st0, country, maxlen=40):
        st = Oll.select_state(st0, torch.zeros(1, dtype=torch.long, device=dev))
        h, st = feed(model, st, enc(f"\n{country}:"))
        out = []
        for _ in range(maxlen):
            with torch.no_grad():
                ch = int(model.symbol_logp(h[None], TXT)[0].argmax())
            if ch == 10:
                break
            out.append(ch)
            h, st = feed(model, st, torch.tensor([[float(ch)]], dtype=torch.float64, device=dev))
        return bytes(out).decode("utf-8", errors="replace")

    def read_all(model, erase_idx=None):
        """read the facts once (no gradient step); with erase_idx, erase that fact's line afterwards"""
        st = model.init_state(1)
        if erase_idx is None:
            _, st = feed(model, st, enc(text))
            return st
        pre = "".join(lines[:erase_idx]); line = lines[erase_idx]; post = "".join(lines[erase_idx + 1:]) + "\n"
        if pre:
            _, st = feed(model, st, enc(pre))
        xb = enc(line); s_ = torch.full(xb.shape, TXT, device=dev); one = torch.ones(xb.shape, device=dev)
        nan = torch.full(xb.shape, float("nan"), dtype=torch.float64, device=dev)
        delta, _ = model.memory_delta(xb, s_, one, st, nan, nan)
        _, st = feed(model, st, xb)
        _, st = feed(model, st, enc(post))
        return model.erase(st, delta, float(len(post.encode("utf-8"))))

    def score(answers):
        exact = [ans == f["capital"] for ans, f in zip(answers, facts)]
        return float(np.mean(exact)), exact

    curve = {}
    for N in (10, 30, 100):                        # recall after reading only the first N facts (capacity curve)
        stN = m.init_state(1)
        _, stN = feed(m, stN, enc("".join(lines[:N]) + "\n"))
        curve[N] = float(np.mean([ask(m, stN, f["country"]) == f["capital"] for f in facts[:N]]))
    st_read = read_all(m)
    ans_read = [ask(m, st_read, f["country"]) for f in facts]
    r_read, ex_read = score(ans_read)
    ans_none = [ask(m, m.init_state(1), f["country"]) for f in facts]           # prior knowledge only
    r_none, _ = score(ans_none)
    moff = fresh()
    with torch.no_grad():
        moff.mem_beta.zero_()
        if moff.copy_out:
            moff.gate_b.fill_(-30.0)
    st_off = read_all(moff)
    r_off, _ = score([ask(moff, st_off, f["country"]) for f in facts])
    RES["C5_one_reading_recall"] = dict(
        n_facts=len(facts), bytes_read=len(text.encode("utf-8")), recall_after_one_reading=r_read, recall_without_reading=r_none,
        recall_vs_facts_read={**curve, len(facts): r_read},
        recall_after_reading_memory_off=r_off, examples=[(f["country"], f["capital"], ans) for f, ans in list(zip(facts, ans_read))[:12]],
        status="PASS" if r_read >= r_none + 0.2 and r_read >= r_off + 0.2 else "FAIL",
        criterion="recall after one reading at least 20 points above both controls")
    print("C5", RES["C5_one_reading_recall"]["status"], dict(read=r_read, none=r_none, memory_off=r_off), flush=True); save()
    if run("C6"):
        ei = next((i for i, ok in enumerate(ex_read[:-5]) if ok), 0)  # erase the first recalled fact (not one of the last 5 lines)
        st_er = read_all(m, ei)
        ans_er = [ask(m, st_er, f["country"]) for f in facts]
        _, ex_er = score(ans_er)
        others = [i for i in range(len(facts)) if i != ei]
        lost = sum(ex_read[i] and not ex_er[i] for i in others)
        changed = sum(ans_read[i] != ans_er[i] for i in others)
        RES["C6_erase_one_fact"] = dict(erased=facts[ei]["country"], recalled_before=ex_read[ei], recalled_after=ex_er[ei],
                                        answer_after=ans_er[ei], other_correct_before=sum(ex_read[i] for i in others),
                                        other_correct_after=sum(ex_er[i] for i in others), other_correct_lost=lost, other_answers_changed=changed,
                                        status=("NOT TESTABLE (fewer than 10 facts recalled)" if sum(ex_read) < 10 else
                                                "PASS" if ex_read[ei] and not ex_er[ei] and lost == 0 else "FAIL"))
        print("C6", RES["C6_erase_one_fact"]["status"], {k: v for k, v in RES["C6_erase_one_fact"].items() if k != "status"}, flush=True); save()

# ------------------------------------------------------------------ C7 a never-seen domain with a phase adapter, no forgetting
if run("C7"):
    t, Z, te0, te1, pm = load_ett("ETTh2", "data/v4")                 # another transformer station: never trained on
    sids = [SID["ett:" + v] for v in ETT_VARS]
    Zs = squash(Z)                                                  # the same squashing as the trained ETTh1 streams
    tr_end = 12 * pm

    def ett2_batch(rng, B, T, lo, hi):
        xs_, ss_, ts_ = [], [], []
        for _ in range(B):
            nv = int(rng.integers(1, 4)); vars_ = np.sort(rng.choice(7, nv, replace=False))
            steps = T // nv + 2
            i0 = int(rng.integers(lo, hi - steps - 1))
            xx, sx, tx = [], [], []
            for i in range(i0, i0 + steps):
                for v in vars_:
                    xx.append(Zs[i, v]); sx.append(sids[v]); tx.append(t[i])
            xs_.append(xx[:T + 1]); ss_.append(sx[:T + 1]); ts_.append(tx[:T + 1])
        X = torch.tensor(np.array(xs_), device=dev); S = torch.tensor(np.array(ss_), device=dev); TT = torch.tensor(np.array(ts_), device=dev)
        dt = torch.diff(TT, dim=1, prepend=TT[:, :1] - 1.0).float().clamp(0, 1e3)
        mask = torch.ones(B, T, dtype=torch.bool, device=dev); mask[:, :8] = False
        return dict(x=X[:, :-1], s=S[:, :-1], dt=dt[:, :-1], q=dt[:, 1:], y=X[:, 1:], s_out=S[:, 1:], mask=mask, t_in=TT[:, :-1], t_out=TT[:, 1:])

    test_b = ett2_batch(np.random.default_rng(5), 48, 256, te0, te1)
    ev = {d: todev(b) for d, b in fixed_eval_set("val").items()}

    def scores(model):
        with torch.no_grad():
            out = {}
            for d, b in list(ev.items()) + [("ETTh2_test", test_b)]:
                l, _ = nll_batch(model, b)
                out[d] = float((l * b["mask"]).sum() / b["mask"].sum())
        return out

    def adapt(model, params, steps, lr):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        rng = np.random.default_rng(0)
        model.train()
        for _ in range(steps):
            b = ett2_batch(rng, 16, 256, 0, tr_end)
            l, _ = nll_batch(model, b)
            loss = (l * b["mask"]).sum() / b["mask"].sum()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        model.eval()

    before = scores(m)
    ma = fresh(); base = ma.phase_state()
    adapt(ma, ma.phase_parameters(), a.adapt_steps, 3e-3)
    with_adapter = scores(ma)
    ma.load_state_dict(base, strict=False)
    removed = scores(ma)
    mf = fresh()
    adapt(mf, list(mf.parameters()), a.adapt_steps, 1e-3)
    full_ft = scores(mf)
    base_d = [d for d in before if d != "ETTh2_test"]
    exact = all(removed[d] == before[d] for d in before)
    RES["C7_new_domain_adapter"] = dict(
        before=before, with_adapter=with_adapter, adapter_removed=removed, full_finetune=full_ft,
        adapter_params=sum(p.numel() for p in ma.phase_parameters()), steps=a.adapt_steps,
        new_domain_gain_adapter=before["ETTh2_test"] - with_adapter["ETTh2_test"],
        new_domain_gain_full=before["ETTh2_test"] - full_ft["ETTh2_test"],
        base_forgetting_full_finetune=float(np.mean([full_ft[d] - before[d] for d in base_d])),
        base_change_adapter_on=float(np.mean([with_adapter[d] - before[d] for d in base_d])),
        base_restored_exactly=exact,
        status="PASS" if with_adapter["ETTh2_test"] < before["ETTh2_test"] and exact else "FAIL")
    print("C7", RES["C7_new_domain_adapter"]["status"], dict(gain_adapter=RES["C7_new_domain_adapter"]["new_domain_gain_adapter"],
          gain_full=RES["C7_new_domain_adapter"]["new_domain_gain_full"], forgetting_full=RES["C7_new_domain_adapter"]["base_forgetting_full_finetune"],
          restored=exact), flush=True); save()

# ------------------------------------------------------------------ C8 learning while living (prequential, held-out text)
if run("C8"):
    wte = np.fromfile("data/wt103/test.bin", dtype=np.uint8)
    wvl = np.fromfile("data/wt103/val.bin", dtype=np.uint8)
    T = 256

    def live_run(model, learn, lr=1e-3, arr=None, n=None):
        arr = wte if arr is None else arr
        n = a.live_segments if n is None else n
        st, losses = model.init_state(1), []
        opt = torch.optim.AdamW(model.phase_parameters(), lr=lr, weight_decay=0.0) if learn else None
        for k in range(n):
            b = text_b(arr, np.array([k * T]), T)
            if learn:
                model.train()
                l, new = nll_batch(model, b, st)
                loss = l.mean()
                losses.append(float(loss.detach()) / math.log(2))  # predicted before the update (prequential)
                opt.zero_grad(); loss.backward(); opt.step()
                st = Oll.detach_state(new)
            else:
                with torch.no_grad():
                    l, st = nll_batch(model, b, st)
                losses.append(float(l.mean()) / math.log(2))
        return np.array(losses)

    # the online learning rate is chosen on validation text, never on the test stream
    nv = max(20, a.live_segments // 2)
    fv = live_run(fresh(), False, arr=wvl, n=nv).mean()
    lr_gain = {lr: float(fv - live_run(fresh(), True, lr, arr=wvl, n=nv).mean()) for lr in (1e-4, 3e-4, 1e-3, 3e-3)}
    lr_best = max(lr_gain, key=lr_gain.get)
    n = a.live_segments
    frozen = live_run(fresh(), False)
    living = live_run(fresh(), True, lr_best)
    h_ = n // 2
    RES["C8_learning_while_living"] = dict(
        stream="WikiText-103 test articles, read once in order", segments=n, bytes=n * T,
        lr_chosen_on_validation=lr_best, validation_gain_by_lr=lr_gain,
        frozen_bpb=float(frozen.mean()), living_bpb=float(living.mean()),
        frozen_second_half=float(frozen[h_:].mean()), living_second_half=float(living[h_:].mean()),
        status="PASS" if living[h_:].mean() < frozen[h_:].mean() else "FAIL")
    print("C8", RES["C8_learning_while_living"]["status"], dict(frozen=float(frozen.mean()), living=float(living.mean()),
          frozen_2nd=float(frozen[h_:].mean()), living_2nd=float(living[h_:].mean())), flush=True); save()

# ------------------------------------------------------------------ C9 long context: carried state vs reset
if run("C9"):
    wva = np.fromfile("data/wt103/val.bin", dtype=np.uint8)
    T, nseg, rows = 256, 32, 8
    starts = np.linspace(0, len(wva) - nseg * T - 2, rows).astype(np.int64)
    res = {}
    for mode in ("carry", "reset"):
        st, per = m.init_state(rows), []
        for k in range(nseg):
            b = text_b(wva, starts + k * T, T)
            with torch.no_grad():
                l, new = nll_batch(m, b, st if mode == "carry" else None)
            st = new if mode == "carry" else None
            per.append(float(l.mean()) / math.log(2))
        res[mode] = per
    deep = lambda v: float(np.mean(v[4:]))
    RES["C9_long_context"] = dict(per_segment=res, carry_segments_4_31=deep(res["carry"]), reset_segments_4_31=deep(res["reset"]),
                                  gain=deep(res["reset"]) - deep(res["carry"]),
                                  status="PASS" if deep(res["carry"]) < deep(res["reset"]) else "FAIL")
    print("C9", RES["C9_long_context"]["status"], dict(carry=deep(res["carry"]), reset=deep(res["reset"])), flush=True); save()

RES["eval_seconds"] = time.time() - t0
save()
print("SUMMARY", {k: v["status"] for k, v in RES.items() if isinstance(v, dict) and "status" in v})
