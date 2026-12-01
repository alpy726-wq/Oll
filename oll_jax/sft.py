"""Supervised fine-tuning for chat on human-written data only (no synthetic or model-generated text):
  OpenAssistant OASST2 (English conversations, human prompts and human replies, best-ranked replies),
  Databricks Dolly 15k (human instructions and answers), GSM8K train (grade-school math with worked solutions),
  MATH train (competition math with worked solutions), MBPP train (Python tasks with solutions and tests).
Format (plain bytes):  <|user|>...<|end|>\n<|assistant|>...<|end|>\n   ; the loss is on the assistant bytes only.
Evaluation sets (GSM8K test, MATH test, MBPP test, HumanEval) are never trained on.

  python -m oll_jax.sft --init /kaggle/input/<pretrain>/ckpt --out /kaggle/working/sft"""
import argparse, io, json, math, os, pickle, sys, time, urllib.request
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UA = {"User-Agent": "oll-research/0.1"}
USER, ASSIST, END = "<|user|>", "<|assistant|>", "<|end|>"


def table(repo, cfg, split):
    import pyarrow.parquet as pq
    urls = json.load(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/datasets/{repo}/parquet/{cfg}/{split}", headers=UA), timeout=120))
    rows = []
    for u in urls:
        rows += pq.read_table(io.BytesIO(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=600).read())).to_pylist()
    return rows


def oasst(split):
    """root-to-reply paths ending in every best-ranked English assistant reply"""
    rows = [r for r in table("OpenAssistant/oasst2", "default", split)
            if r["lang"] == "en" and str(r["deleted"]) == "False" and str(r["synthetic"]) == "False" and str(r["review_result"]) != "False"]
    by = {r["message_id"]: r for r in rows}
    out = []
    for r in rows:
        if r["role"] != "assistant" or str(r["rank"]) not in ("0", "0.0", "None"):
            continue
        path, cur = [], r
        while cur is not None:
            path.append(cur)
            cur = by.get(cur["parent_id"])
        path = path[::-1]
        if path[0]["parent_id"] not in (None, "None") or path[0]["role"] != "prompter":
            continue
        out.append([(m["role"] == "assistant", m["text"]) for m in path])
    return out


def examples(split="train"):
    ex = oasst("train" if split == "train" else "validation")
    if split == "train":
        ex += [[(False, r["instruction"] + (("\n\n" + r["context"]) if r["context"] else "")), (True, r["response"])]
               for r in table("databricks/databricks-dolly-15k", "default", "train")]
        import re  # GSM8K's calculator annotations <<48+24=72>> are not part of the human-written solution text
        ex += [[(False, r["question"]), (True, re.sub(r"<<[^>]*>>", "", r["answer"]))] for r in table("openai/gsm8k", "main", "train")]
        for c in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
            ex += [[(False, r["problem"]), (True, r["solution"])] for r in table("EleutherAI/hendrycks_math", c, "train")]
        ex += [[(False, r["text"] + "\nYour code should pass these tests:\n" + "\n".join(r["test_list"])), (True, r["code"])]
               for r in table("google-research-datasets/mbpp", "full", "train")]
    return ex


def render(turns):
    """bytes and loss mask (1 on assistant text and its end marker)"""
    b, m = [], []
    for is_a, text in turns:
        head = (ASSIST if is_a else USER).encode()
        body = (text.strip() + END + "\n").encode("utf-8", errors="replace")
        b += list(head) + list(body); m += [0] * len(head) + [int(is_a)] * len(body)
    return b, m


def pack(exs, T, rng):
    """rows of T+1 bytes (examples concatenated in random order, never split unless longer than a row) + masks"""
    order = rng.permutation(len(exs))
    rows, masks, cb, cm = [], [], [], []
    for i in order:
        b, m = render(exs[i])
        b, m = b[:T + 1], m[:T + 1]
        if len(cb) + len(b) > T + 1:
            pad = T + 1 - len(cb)
            rows.append(cb + [10] * pad); masks.append(cm + [0] * pad); cb, cm = [], []
        cb += b; cm += m
    if cb:
        pad = T + 1 - len(cb); rows.append(cb + [10] * pad); masks.append(cm + [0] * pad)
    return np.array(rows, dtype=np.int32), np.array(masks, dtype=np.float32)


if __name__ == "__main__":
    import jax, jax.numpy as jnp, optax, torch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from oll_jax import model as J
    from oll_jax.convert import from_torch, to_torch
    from oll_jax.train_sizes import build

    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="pretraining ckpt dir (state.pkl)")
    ap.add_argument("--out", default="/kaggle/working/sft")
    ap.add_argument("--T", type=int, default=1024); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0, help="(pipeline test) use only this many examples")
    a = ap.parse_args()
    st = pickle.load(open(os.path.join(a.init, "state.pkl"), "rb"))
    ar = st["args"]
    tm = build(ar["size"], RM=ar["RM"], orders=ar["orders"], heads=ar["heads"], halflife=ar["halflife"], mlp=ar["mlp"], attn_every=ar["attn_every"])
    C, CFG = J.constants(tm), J.config_of(tm)
    exs = examples("train"); vex = examples("validation")
    if a.limit:
        exs, vex = exs[:a.limit], vex[:max(8, a.limit // 10)]
    rng = np.random.default_rng(0)
    vx, vm = pack(vex, a.T, rng)
    print(f"{len(exs)} training conversations, {len(vex)} held-out (OASST2 validation)", flush=True)
    devs = jax.devices(); mesh = Mesh(np.array(devs), ("data",)); rep, shard = NamedSharding(mesh, P()), NamedSharding(mesh, P("data"))
    n_rows = len(pack(exs, a.T, np.random.default_rng(1))[0])
    steps = max(1, int(a.epochs * n_rows / a.batch))
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, min(100, steps // 10 + 1), steps, end_value=0.1 * a.lr)
    DECAY = (".W.V", ".m1.weight", ".m2.weight", ".wq", ".wk", ".wv", ".wo", "gate_h.weight", ".sync.kp", ".sync.kq")
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=0.01,
                                                                   mask=lambda p: {k: any(k.endswith(d) for d in DECAY) for k in p}))
    params = jax.device_put({k: jnp.asarray(v) for k, v in st["params"].items()}, rep)
    ostate = jax.device_put(opt.init(params), rep)

    def loss_fn(p, xb, mb):
        l = J.nll(p, C, CFG, xb[:, :-1], xb[:, 1:])
        return (l * mb[:, 1:]).sum() / jnp.maximum(mb[:, 1:].sum(), 1.0)

    @jax.jit
    def step(p, s, xb, mb):
        loss, g = jax.value_and_grad(loss_fn)(p, xb, mb)
        up, s2 = opt.update(g, s, p)
        ok = jnp.isfinite(loss) & jnp.isfinite(optax.global_norm(g))
        keep = lambda n, o: jax.tree_util.tree_map(lambda x, y: jnp.where(ok, x, y), n, o)
        return keep(optax.apply_updates(p, up), p), keep(s2, s), loss

    ev = jax.jit(loss_fn)

    def held_out(p):
        tot = [float(ev(p, jax.device_put(vx[i:i + len(devs)], shard), jax.device_put(vm[i:i + len(devs)], shard)))
               for i in range(0, len(vx) - len(devs) + 1, len(devs))]
        return float(np.mean(tot)) / math.log(2)

    os.makedirs(a.out, exist_ok=True)
    log = [dict(step=0, heldout_bits_per_assistant_byte=held_out(params))]
    print(log[-1], flush=True)
    k, epoch = 0, 0
    while k < steps:
        X, Mk = pack(exs, a.T, np.random.default_rng(100 + epoch)); epoch += 1
        for i in range(0, len(X) - a.batch + 1, a.batch):
            params, ostate, loss = step(params, ostate, jax.device_put(X[i:i + a.batch], shard), jax.device_put(Mk[i:i + a.batch], shard))
            k += 1
            if k % 50 == 0:
                print(dict(step=k, bits=round(float(loss) / math.log(2), 3)), flush=True)
            if k >= steps:
                break
        log.append(dict(step=k, heldout_bits_per_assistant_byte=held_out(params))); print(log[-1], flush=True)
    to_torch(tm, jax.device_get(params))
    torch.save(dict(config=tm.config, model=tm.state_dict(), sft=log, chat_format=dict(user=USER, assistant=ASSIST, end=END)),
               os.path.join(a.out, "model.pt"))
    pickle.dump(dict(params=jax.device_get(params), args=ar, config=CFG, sft_log=log), open(os.path.join(a.out, "state.pkl"), "wb"))
    json.dump(log, open(os.path.join(a.out, "sft_log.json"), "w"), indent=1)
    print("saved", a.out, flush=True)
