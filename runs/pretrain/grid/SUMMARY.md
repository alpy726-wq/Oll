# WikiText-103 proxy grid (~230-340k params, T=256, B=16, 150 min on one free 4-vCPU runner each, 2 seeds)

val_bpb: held-out WikiText-103 validation, 64 random 256-byte windows, state reset (lower is better).
long: 8 stretches x 32 consecutive segments of validation text; "carry" keeps the state, "reset" starts each segment fresh.

| run | params | bytes read (MB) | val bpb s0 / s1 | long, segments 16-31: carry / reset |
|---|---|---|---|---|
| A v2 frozen | 233k | 19 / 23 | 2.276 / 2.245 | - / 2.29, 2.25 |
| B v3 + 8 memory timescales | 233k | 9 / 11 | 2.581 / 2.461 | 3.03, 3.16 / 2.57, 2.45 |
| C B + carried-state training | 233k | 11 / 10 | 3.344 / 3.464 | 3.07, 3.21 / 3.35, 3.44 |
| D C + selective clock | 266k | 8 / 7 | 3.484 / 4.050 | 3.19, 3.66 / 3.47, 4.00 |
| E C + channel MLP (R 80) | 314k | 15 / 10 | 2.994 / 3.130 | 2.68, 2.91 / 2.96, 3.10 |
| F all (R 80) | 335k | 9 / 7 | 3.214 / 3.356 | 2.98, 3.18 / 3.18, 3.32 |
| G transformer (d96, 2 layers) | 298k | 433 / 404 | 1.945 / 1.950 | - / 1.98, 1.98 |
| G transformer, stopped at equal data (this box) | 298k | 30 / 21 | 2.515 / 2.650 | |

Findings
1. Equal compute: the transformer wins clearly (1.95 vs 2.25 for the best machine) because it reads ~20x more text
   in the same time on CPU.
2. Equal data: the v2 machine is better per byte (2.25-2.28 after 19-23 MB vs transformer 2.52 after 30 MB and 2.65
   after 21 MB, each with its own full schedule). The architecture is more data-efficient; its problem is speed.
3. None of the v3 changes pays off at this budget. Each one slows the step (fewer bytes read) and val gets worse.
4. Carried-state training works as a mechanism (carry beats reset by 0.15-0.3 bpb deep into a document) but the
   carried models are far worse overall: correlated batches, truncated gradients and fewer bytes. Without carry training
   (B) the carried state hurts (memory not trained to stay clean).
5. Selective clock: slower (general scan instead of FFT) and worse. Channel MLP: the best of the carried variants.

Decision: keep v2 as the core. The way forward is throughput (GPU kernels for the phase memory and the oscillator
scan), not more mechanisms. Long-memory work resumes when it can be trained at a scale where it is not data-starved.
