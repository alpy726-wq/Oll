# Memory design: what the proxies show (233k parameters, WikiText + v4 mix)

## 1. Carried-state training hurts
| run (30M events unless noted) | trained with carried state | WikiText val (fresh windows) | long documents, carried state (segments 4-31) | same, reset |
|---|---|---|---|---|
| mem_h1 s0 / s1 | no | 2.475 / 2.424 | 2.431 (s0) | 2.432 |
| mem_h1c s0 / s1 | yes (half the rows) | 2.903 / 2.789 | 2.702 (s0) | 2.864 |
| oll_h1 s0 / s1 (85M / 81M events) | no | 2.190 / 2.155 | 2.096 / 2.073 | 2.158 / 2.128 |
| oll_h2w s0 / s1 (68M / 52M, slow head) | yes | 2.632 / 2.760 | 2.391 / 2.499 | 2.577 / 2.704 |
| oll_h2c s0 / s1 (63M / 57M, slow head) | yes | 2.701 / 2.596 | 2.455 / 2.376 | 2.642 / 2.553 |

Training with a carried state makes the model worse by ~0.4 bits/byte, also when it is evaluated with a carried state.
The mechanism is exact (segments == whole pass, tests); the loss is in what the training learns. A model trained
without it still gains from a carried state at test time (2.07-2.10 vs 2.13-2.16 on long documents).

## 2. Recall after one reading (243 real country:capital facts, read once, no gradient step)
| checkpoint | model output (learned gate) | memory read directly (copy read-out, gate open), 60 facts |
|---|---|---|
| oll_h1 (fast memory only) | 2% | 17% |
| oll_h2w (slow memory head) | 0% | 73%; 80% with anchored keys and a 4096-wide memory |

The slow head keeps the facts; the learned gate does not use them (training windows never reward copying from
thousands of bytes back). Trusting every confident copy (copy read-out whenever its top probability > 0.5-0.9) brings
recall to 38-70% but ruins language modelling (2.63 -> 4.7-7.7 bits/byte), so it cannot be the default.

## 3. A slow head without carried training, and recall read from the memory itself
| run (30M events) | WikiText val | recall, model output | recall, copy read-out forced | recall, memory read directly (orders >= 8, anchored, RM 4096) |
|---|---|---|---|---|
| mem_h1 s1 (fast memory only) | 2.424 (s0 2.475) | 5% | 13% | 50% |
| mem_h2nc s1 (slow head, read only through the copy path, no carried training) | 2.427 | 2% | 20-28% | **98.3%** |
| oll_h2w s0 (slow head, carried training) | 2.632 | 0% | 73% | 96.7% |
(recall: 60 real country:capital facts read once, no gradient step, exact match of the whole capital.
All 243 facts, mem_h2nc s1, memory read directly with anchored keys and width 4096: 90.5% (orders >= 8; this proxy has
orders only up to 12 — the untrained memory with orders up to 24 recalls 97.9%); width 1024 without anchoring: 8-28%.)

The slow head costs nothing in language modelling when it does not feed the trunk and is not trained with a carried
state (2.427 vs 2.424-2.475). Reading the answer directly from the memory's long, exact contexts recovers 98% of the
facts; the learned read-out weights favour short contexts and do not.

## Decision
- TPU pretraining: no carried-state rows.
- Memory of the text model (oll_jax/train_sizes.py): fast head + slow head (half-life 8000 at birth, learned), the slow
  head read only through the copy path (slow_in_trunk=False), anchored keys, orders 1,4,8,12,16,24, width 4096.
- Recall of what was read: Life.recall / `/recall` in oll_live.py decodes every byte from the memory (Oll.memory_logits).
  Ordinary chat answers with the learned output; it is not claimed that it uses long-range memory by itself.
