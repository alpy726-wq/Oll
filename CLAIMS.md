# What the one model (Oll) claims, and how each claim is checked

One model class (`pfm/oll.py`), one trained checkpoint, one report. A claim counts only when its check passes on
that model; a failing claim is fixed or withdrawn, never reworded into a pass.

## A. Representation (exact mathematics, no training) — `audit/verify_oll.py`
| id | claim | check | pass if |
|---|---|---|---|
| A1 | b(a)·b(c) = A·b(a+c) (group law) | 300 random pairs in ±1e5, R=2048, float64 | max dev < 1e-8 |
| A2 | constant norm Σ1/p | 300 random x | spread < 1e-9 |
| A3 | Gram depends on x−y only (closed form) | 100 random x | dev < 1e-8 |
| A4 | continuity: 1−cos ~ δ² | ratio for 10× δ | 100 ± 1 |
| A5 | typed streams: role binding is exactly invertible | unbind role of every stream | dev < 1e-12 |
| A6 | integer channel: n·m ↦ phase sum | 200 random pairs | dev < 1e-9 |

## B. Machine mechanics (any weights) — `tests/test_oll.py`, `audit/verify_oll.py`
| id | claim | pass if |
|---|---|---|
| B1 | Oll equals the reference OneMachine (values and gradients, all five domains) | rel. dev < 2e-4 (values), < 2e-3 (grads) |
| B2 | segment-by-segment == whole == one event at a time (constant-size state) | rel. dev < 2e-4 |
| B3 | continuous time: advancing by dt1 then dt2 == dt1+dt2 (no input); FFT path == scan path | rel. dev < 1e-5 |
| B4 | reversible trunk: inverse recovers the input (float64) | rel. err < 1e-9 |
| B5 | output densities integrate to 1 (closed-form Z), discrete distributions sum to 1 | |∫−1| < 1e-3 |
| B6 | memory erase is exact: erasing a segment == never having written it; other content unchanged | rel. dev < 1e-4 |
| B7 | adapter removal restores the base model exactly | max dev = 0 |
| B8 | GPU code path == CPU code path (values and gradients) | rel. dev < 1e-3 (needs a GPU) |

## C. Trained capabilities (one checkpoint, held-out real data only) — `eval_oll.py`
| id | claim | reference / pass if |
|---|---|---|
| C1 | predicts held-out real data better than a no-learning reference | better on ≥ 4 of 5 domains (weather, grid, market, audio, text) |
| C2 | calibrated predictive densities | CRPS below a no-learning Gaussian on ≥ 4 of 5 held-out sets; densities integrate to 1 |
| C3 | robust to missing data | NLL per event with 75% of events removed within 1 nat of the full stream |
| C4 | more data-efficient than a same-size transformer | lower held-out WikiText bits/byte at equal text read, 2 seeds each |
| C5 | remembers after one reading: (a) through its own output, (b) in the explicit recall mode (memory read directly) | (a) FAILS on every trained proxy (0-5%); (b) 98.3% of 60 real facts on the slow-head proxy that costs no language quality (runs/pretrain/oll/MEMORY_DECISION.md) |
| C6 | erases one fact | the fact is no longer recalled; every other answer unchanged |
| C7 | learns a new domain without forgetting | phase adapter improves a never-seen domain; base domains unchanged exactly after removal |
| C8 | learns while living | online adapter updates on a held-out stream lower the running loss vs the same model frozen |
| C9 | long context | carried state lowers bits/byte deep into held-out documents vs reset |
| C10 | streaming == full pass and invertibility hold on the trained weights | as B2, B4 |

## L. Living as one system (`pfm/life.py`) — `tests/test_life.py`
| id | claim | pass if |
|---|---|---|
| L1 | reading a stream in pieces == reading it at once (surprise and memory) | rel. dev < 2e-4 |
| L2 | forget(span): the long-term memory equals one that never stored the span | rel. dev < 1e-4 |
| L3 | answering leaves the life unchanged unless committed | bitwise |
| L4 | learning while living lowers the surprise on what it keeps reading; the base model is restorable exactly | |
| L5 | sensor streams with real, irregular time: pieces == at once | rel. dev < 2e-4 |

Results: `runs/oll_report.json` (generated), summarised in `runs/OLL_REPORT.md`.
