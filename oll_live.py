"""The model alive: chat with it; it keeps learning from what you write while it runs, and saves its whole life
(state, memory, adapter, what it may consolidate) after every exchange, so it continues where it stopped.

  python oll_live.py --model model.pt --life life/        (model.pt: oll_jax/sft.py output, PyTorch format)

Commands:  /remember NAME  (the next message is a named span)   /forget NAME   /recall PROMPT (answer from the memory itself)
           /sleep   /save   /stats   /quit
It learns from your messages (online, phase adapter; prequential surprise is shown), never from its own answers."""
import argparse, os, sys, time
import torch

from pfm.oll import Oll
from pfm.one import Stream
from pfm.life import Life


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = {k: v for k, v in ck["config"].items() if k != "streams"}
    for k in ("mem_orders", "head_halflife"):
        cfg[k] = tuple(cfg[k])
    streams = [Stream(n, k, scale=s, window=tuple(w), n_symbols=ns) for n, k, s, w, ns in ck["config"]["streams"]]
    m = Oll(streams, **cfg).to(device)
    m.load_state_dict(ck["model"])
    fmt = ck.get("chat_format", dict(user="<|user|>", assistant="<|assistant|>", end="<|end|>"))
    return m.eval(), fmt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--life", default="life")
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--no_learn", action="store_true")
    ap.add_argument("--max_answer", type=int, default=600); ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--sleep_every", type=int, default=50, help="consolidate after this many messages (0 = only on /sleep)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    m, fmt = load_model(a.model, a.device)
    life = Life(m, lr=a.lr, learn=not a.no_learn)
    os.makedirs(a.life, exist_ok=True)
    snap = os.path.join(a.life, "life.pt")
    if os.path.exists(snap):
        life.load(snap); print(f"(continuing a life of {life.clock:.0f} events)")
    else:
        print("(a new life)")
    pending_span, n_msg = None, 0
    while True:
        try:
            msg = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg.startswith("/"):
            cmd, *arg = msg.split(maxsplit=1)
            if cmd == "/quit":
                break
            elif cmd == "/remember" and arg:
                pending_span = arg[0]; print(f"(the next message is remembered as '{pending_span}')")
            elif cmd == "/forget" and arg:
                if arg[0] in life.spans:
                    life.forget(arg[0]); print(f"('{arg[0]}' removed from the memory and from what sleep would consolidate)")
                else:
                    print("(no such span)")
            elif cmd == "/recall" and arg:
                print("oll (from memory)>", life.recall(arg[0]))
            elif cmd == "/sleep":
                r = life.sleep(); print(f"(slept: surprise on recent text {r[0]:.2f} -> {r[1]:.2f} bits/byte)" if r else "(nothing to consolidate)")
            elif cmd == "/stats":
                print(dict(events=int(life.clock), spans=list(life.spans), replay_bytes=sum(len(r[1]) for r in life.replay),
                           recent=life.log[-3:]))
            life.save(snap)
            continue
        t0 = time.time()
        sur = life.read_text(f"{fmt['user']}{msg}{fmt['end']}\n", span=pending_span)
        pending_span = None
        answer = life.generate(fmt["assistant"], n=a.max_answer, temperature=a.temperature, stop=fmt["end"], commit=True)
        answer = answer.split(fmt["end"])[0]
        life.read_text("\n", learn=False)
        print(f"oll> {answer}")
        print(f"     (your message: {float(sur.mean()) if len(sur) else float('nan'):.2f} bits/byte of surprise; {time.time() - t0:.1f}s)")
        n_msg += 1
        if a.sleep_every and n_msg % a.sleep_every == 0:
            life.sleep()
        life.save(snap)
    life.save(snap)
    print("(saved; it will continue from here)")


if __name__ == "__main__":
    main()
