"""Standard evaluation of a trained checkpoint (pretrained or chat-tuned), on the accelerator, test splits only:
  - multiple choice by continuation log-likelihood (lm-evaluation-harness formats): hellaswag, arc_easy,
    arc_challenge, piqa, winogrande, sciq, lambada_openai (gpu/evals.py)
  - GSM8K test: greedy answer in the chat format, the final number compared with the reference (exact match)
  - HumanEval: greedy completion of the function, executed against its tests in a subprocess (pass@1)
python -m oll_jax.evaluate --ckpt /kaggle/working/sft --out /kaggle/working/eval.json [--limit N]"""
import argparse, json, math, os, pickle, re, subprocess, sys, tempfile, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
from oll_jax import model as J
from oll_jax.train_sizes import build
from oll_jax.sft import table, USER, ASSIST, END


def load(ckpt):
    st = pickle.load(open(os.path.join(ckpt, "state.pkl"), "rb"))
    ar = st["args"]
    tm = build(ar["size"], RM=ar["RM"], orders=ar["orders"], heads=ar["heads"], halflife=ar["halflife"], mlp=ar["mlp"], attn_every=ar["attn_every"])
    return {k: jnp.asarray(v) for k, v in st["params"].items()}, J.constants(tm), J.config_of(tm)


class Model:
    def __init__(self, p, c, cfg, T=1024, B=16):
        self.p, self.c, self.cfg, self.T, self.B = p, c, cfg, T, B
        self._lp = jax.jit(lambda q, x: J.log_probs(q, c, cfg, J.forward(q, c, cfg, x)))

    def log_probs(self, rows):
        """rows: list of byte lists (<= T); right-padded; -> list of (len, 256) log-probabilities of the next byte"""
        out = []
        for i in range(0, len(rows), self.B):
            chunk = rows[i:i + self.B]
            X = np.full((self.B, self.T), 10, dtype=np.int32)
            for j, r in enumerate(chunk):
                X[j, :len(r)] = r
            lp = np.asarray(self._lp(self.p, jnp.asarray(X)))
            out += [lp[j, :len(r)] for j, r in enumerate(chunk)]
        return out

    def generate(self, prompts, max_new=300, stops=(END,)):
        """greedy; right padding is harmless for a causal model; each row stops at its first stop string"""
        res = []
        for i in range(0, len(prompts), self.B):
            keep = self.T - max_new if self.T - max_new >= self.T // 4 else self.T // 2   # room for the answer
            rows = [list(p.encode("utf-8"))[-keep:] for p in prompts[i:i + self.B]]
            n0 = [len(r) for r in rows]
            X = np.full((self.B, self.T), 10, dtype=np.int32)
            for j, r in enumerate(rows):
                X[j, :len(r)] = r
            L = np.array(n0 + [1] * (self.B - len(rows)))
            done = np.zeros(self.B, bool); done[len(rows):] = True
            for _ in range(max_new):
                lp = np.asarray(self._lp(self.p, jnp.asarray(X)))
                nxt = lp[np.arange(self.B), L - 1].argmax(-1)
                for j in range(self.B):
                    if not done[j] and L[j] < self.T:
                        X[j, L[j]] = nxt[j]; L[j] += 1
                        tail = bytes(X[j, n0[j]:L[j]].astype(np.uint8)).decode("utf-8", "replace") if j < len(rows) else ""
                        if any(s in tail for s in stops):
                            done[j] = True
                if done.all():
                    break
            for j in range(len(rows)):
                t = bytes(X[j, n0[j]:L[j]].astype(np.uint8)).decode("utf-8", "replace")
                for s in stops:
                    t = t.split(s)[0]
                res.append(t)
        return res


def multiple_choice(m, tasks, cache, limit):
    from gpu.evals import items, RANDOM
    out = {}
    for task in tasks:
        its = items(task, cache)
        if limit:
            its = [its[i] for i in np.random.default_rng(0).permutation(len(its))[:limit]]
        rows, spans = [], []
        for ch, _ in its:
            for ctx, cont in ch:
                c_, k_ = ctx.encode("utf-8"), cont.encode("utf-8")
                full = list((b"\n" + c_ + k_)[-m.T:])
                rows.append(full); spans.append(min(len(k_), len(full) - 1))
        lps = m.log_probs(rows)
        k, acc, accn, bits, nb = 0, 0, 0, 0.0, 0
        for ch, gold in its:
            sc = []
            for _ in ch:
                r, n, lp = rows[k], spans[k], lps[k]; k += 1
                ll = float(sum(lp[len(r) - 1 - n + t, r[len(r) - n + t]] for t in range(n)))
                greedy = all(int(lp[len(r) - 1 - n + t].argmax()) == r[len(r) - n + t] for t in range(n))
                sc.append((ll, n, greedy))
            if task == "lambada_openai":
                acc += sc[0][2]; bits -= sc[0][0] / math.log(2); nb += sc[0][1]
            else:
                acc += int(np.argmax([s[0] for s in sc]) == gold); accn += int(np.argmax([s[0] / max(s[1], 1) for s in sc]) == gold)
        n = len(its)
        out[task] = dict(n=n, acc=acc / n, random=RANDOM[task])
        if task == "lambada_openai":
            out[task]["bits_per_byte_last_word"] = bits / max(nb, 1)
        else:
            out[task]["acc_norm"] = accn / n
        print(task, json.dumps(out[task]), flush=True)
    return out


def last_number(t):
    t = t.replace(",", "")
    if "####" in t:
        t = t.split("####")[-1]
    nums = re.findall(r"-?\d+\.?\d*", t)
    return nums[-1].rstrip(".") if nums else None


def gsm8k(m, limit):
    rows = table("openai/gsm8k", "main", "test")
    if limit:
        rows = rows[:limit]
    outs = m.generate([f"{USER}{r['question']}{END}\n{ASSIST}" for r in rows], max_new=400)
    ok = [last_number(o) is not None and float(last_number(o)) == float(last_number(r["answer"])) for o, r in zip(outs, rows)]
    return dict(n=len(rows), exact_match=float(np.mean(ok)), examples=[(r["question"][:80], o[:200]) for r, o in list(zip(rows, outs))[:3]])


def humaneval(m, limit):
    rows = table("openai/openai_humaneval", "openai_humaneval", "test")
    if limit:
        rows = rows[:limit]
    outs = m.generate([r["prompt"] for r in rows], max_new=300, stops=("\ndef ", "\nclass ", "\nif __name__", "\nprint(", END))
    passed = []
    for r, o in zip(rows, outs):
        prog = r["prompt"] + o + "\n\n" + r["test"] + f"\ncheck({r['entry_point']})\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(prog)
        try:
            passed.append(subprocess.run([sys.executable, f.name], capture_output=True, timeout=10).returncode == 0)
        except subprocess.TimeoutExpired:
            passed.append(False)
        os.unlink(f.name)
    return dict(n=len(rows), pass_at_1=float(np.mean(passed)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--T", type=int, default=1024); ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--tasks", default="hellaswag,arc_easy,arc_challenge,piqa,winogrande,sciq,lambada_openai")
    ap.add_argument("--cache", default="/tmp/oll_evals")
    ap.add_argument("--skip", default="", help="comma list: mc, gsm8k, humaneval")
    a = ap.parse_args()
    p, c, cfg = load(a.ckpt)
    m = Model(p, c, cfg, a.T, a.B)
    res = dict(ckpt=a.ckpt, limit=a.limit)
    t0 = time.time()
    if "mc" not in a.skip:
        res["multiple_choice"] = multiple_choice(m, a.tasks.split(","), a.cache, a.limit)
    if "gsm8k" not in a.skip:
        res["gsm8k"] = gsm8k(m, a.limit); print("gsm8k", res["gsm8k"]["exact_match"], flush=True)
    if "humaneval" not in a.skip:
        res["humaneval"] = humaneval(m, a.limit); print("humaneval", res["humaneval"]["pass_at_1"], flush=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(a.out, "w"), indent=1)
