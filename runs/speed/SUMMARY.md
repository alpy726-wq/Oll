# Throughput optimisation (commit dc362dc): speed and result equivalence

Frozen config, real_train.py 3000 steps, B16 T128, same data, CPU.

End-to-end wall time: old code 4061 s -> new code 2201 s (1.85x); fwd+bwd events/s 985 -> 2266.

## VAL (bits/byte for text, nats for continuous; lower is better)

| run | code | machine | seed | weather | grid | market | audio | text |
|---|---|---|---|---|---|---|---|---|
| ablate/frozen_s0 | old | GH runner | 0 | -1.330 | -0.079 | -0.655 | -1.747 | 3.977 |
| speed/frozen_oldcode_local_s0 | old | this box | 0 | -1.310 | -0.055 | -0.649 | -1.774 | 4.064 |
| speed/frozen_fast_s0 | new | this box | 0 | -1.339 | -0.068 | -0.624 | -1.777 | 4.167 |
| ablate/frozen_s1 | old | GH runner | 1 | -1.352 | -0.191 | -0.649 | -1.781 | 4.046 |
| speed/frozen_fast_s1 | new | this box | 1 | -1.350 | -0.173 | -0.610 | -1.783 | 3.846 |

Mean text: old 4.012 (runner pair) / new 4.007. The sign of new-vs-old flips between seeds
(+0.10 seed 0, -0.20 seed 1); identical old code on two CPUs differs by 0.087.
Verdict: the optimisation is result-neutral.

Side finding: text VAL trajectory noise at this budget is ~+-0.2 bits/byte, larger than
assumed in runs/ablate/SUMMARY.md. Ablation deltas below ~0.2 on text (anticipation, copy,
context orders, and arguably query/meaning) are not significant with 2 seeds; only
seasonal/clock (+0.8..0.9 total) is clearly established.
