"""Collects every result about the one model into runs/oll_report.json and runs/OLL_REPORT.md:
  - per trained checkpoint: the claims C1-C9 (capabilities*.json from eval_oll.py), C10 (verify json)
  - C4: held-out WikiText bits/byte of each Oll run vs the same-size transformer at the same bytes of text
  - the trunk-extension comparison at equal data (runs tb_*)
Nothing is computed here except interpolation of the transformer's curve; every number comes from a result file."""
import glob, json, os
import numpy as np

ROOT = "runs/pretrain/oll"
GPT = sorted(glob.glob("runs/pretrain/gpt_eq_*/progress.json"))


def gpt_at(nbytes):
    """transformer (same size) bits/byte after training on exactly nbytes of WikiText, interpolated in log(bytes)
    between the runs trained to fixed budgets (each with its own full schedule); mean and spread over seeds"""
    pts = {}
    for f in GPT:
        d = json.load(open(f)); c = d["curve"][-1]
        pts.setdefault(c["bytes"], []).append(c["val_bpb"])
    xs = sorted(pts)
    if not xs or nbytes < xs[0] or nbytes > xs[-1]:
        return None
    lx = np.log(xs); ys = [np.mean(pts[x]) for x in xs]; lo = [min(pts[x]) for x in xs]; hi = [max(pts[x]) for x in xs]
    f = lambda v: float(np.interp(np.log(nbytes), lx, v))
    return dict(mean=f(ys), best_seed=f(lo), worst_seed=f(hi))


rows, claims = [], {}
for d in sorted(glob.glob(f"{ROOT}/*/progress.json")):
    tag = d.split("/")[-2]
    p = json.load(open(d)); last = p["curve"][-1]
    r = dict(tag=tag, params=p["params"], done=p["done"], round=p["round"], text_MB=last["text_bytes"] / 1e6, events_M=last["events"] / 1e6,
             wiki_val_bpb=last["wiki_val_bpb"], v4_val={k[7:]: v for k, v in last.items() if k.startswith("v4_val_")},
             config={k: p["config"].get(k) for k in ("R", "L", "RM", "mem_heads", "selective", "mlp", "attn_every")},
             carry=p["args"].get("carry", 0))
    g = gpt_at(last["text_bytes"])
    if g:
        r["gpt_same_bytes"] = g
        r["C4_more_data_efficient"] = last["wiki_val_bpb"] < g["best_seed"]
    for cf in sorted(glob.glob(os.path.join(os.path.dirname(d), "capabilities*.json"))):
        c = json.load(open(cf))
        r.setdefault("capabilities", {})[os.path.basename(cf)] = {k: v.get("status") for k, v in c.items() if isinstance(v, dict) and "status" in v}
        r.setdefault("capability_numbers", {})[os.path.basename(cf)] = {
            k: {kk: vv for kk, vv in v.items() if kk not in ("per_segment", "examples", "sets", "before", "with_adapter", "adapter_removed", "full_finetune")}
            for k, v in c.items() if isinstance(v, dict) and "status" in v}
    vf = os.path.join(os.path.dirname(d), "verify.json")
    if os.path.exists(vf):
        v = json.load(open(vf))
        r["verify"] = dict(passed=sum(x["status"] == "PASS" for x in v.values()), failed=[k for k, x in v.items() if x["status"] == "FAIL"])
    rows.append(r)

out = dict(runs=rows, transformer_points={os.path.basename(os.path.dirname(f)): json.load(open(f))["curve"][-1] for f in GPT})
json.dump(out, open("runs/oll_report.json", "w"), indent=1)

L = ["# The one model (Oll): results", "",
     "Held-out WikiText-103 bits/byte (64 fixed windows, lower is better); the transformer column is the same-size",
     "transformer trained on the same number of text bytes (mean of 2 seeds; Oll's bytes include book text, which favours",
     "the transformer).", "",
     "| run | params | text read (MB) | Oll bpb | transformer bpb at same bytes | C4 |", "|---|---|---|---|---|---|"]
for r in rows:
    g = r.get("gpt_same_bytes")
    L.append(f"| {r['tag']}{'' if r['done'] else ' (running)'} | {r['params'] / 1e3:.0f}k | {r['text_MB']:.1f} | {r['wiki_val_bpb']:.3f} | "
             + (f"{g['mean']:.3f} ({g['best_seed']:.3f}-{g['worst_seed']:.3f})" if g else "outside measured range") + " | "
             + ("PASS" if r.get("C4_more_data_efficient") else ("FAIL" if g else "-")) + " |")
caps = [r for r in rows if r.get("capabilities")]
if caps:
    L += ["", "## Claims on each trained checkpoint", ""]
    for r in caps:
        for f, c in r["capabilities"].items():
            L.append(f"**{r['tag']}** ({f}): " + ", ".join(f"{k.split('_')[0]} {v}" for k, v in c.items()))
            L.append("")
open("runs/OLL_REPORT.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
