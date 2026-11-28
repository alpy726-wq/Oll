# Leave-one-out ablation of the full model (CPU, 3000 steps, RM 1024, 2 seeds, same protocol as runs/oll2)

Delta = (full model minus one feature) - (full model), seed-averaged. Losses: nats for sensors, bits/byte for text.
Lower is better, so a NEGATIVE delta means removing the feature HELPS.

| removed            | weather | grid   | market | audio  | text   | sum (val) | sum (test) |
|--------------------|---------|--------|--------|--------|--------|-----------|------------|
| meaning memory (0) | -0.013  | -0.006 | -0.007 | +0.009 | -0.077 | -0.094    | -0.180     |
| context orders     | +0.049  | +0.001 | -0.013 | +0.010 | +0.016 | +0.063    | -0.002     |
| copy read-out      | +0.001  | -0.042 | +0.021 | +0.020 | +0.021 | +0.021    | -0.052     |
| query head         | -0.091  | -0.056 | +0.078 | -0.093 | -0.015 | -0.178    | -0.340     |
| anticipation       | -0.051  | -0.144 | +0.069 | +0.073 | +0.043 | -0.009    | -0.097     |
| seasonal memory    | +0.426  | +0.399 | +0.023 | +0.026 | +0.021 | +0.894    | +0.680     |
| clock + seasonal   | +0.334  | +0.334 | +0.120 | +0.033 | +0.012 | +0.832    | +0.695     |
| (Oll-2 base, RM512)| -0.142  | -0.058 | -0.020 | -0.099 | -0.078 | -0.397    | -0.577     |

Seed spread of the full model (val): weather 0.004, grid 0.063, market 0.020, audio 0.001, text 0.010.

Decision (to be confirmed by runs/ablate/frozen_s{0,1} against base_RM1024_s{0,1}):
- drop the query head: hurts weather, grid, audio; helps only market.
- drop meaning memory from the language-model trunk: costs 0.077 bits/byte on text, both seeds; meaning retrieval
  stays in Oll-Reader, where it is measured.
- keep seasonal + clock (largest single contribution), context orders, copy read-out, anticipation.

## Confirmation: frozen config vs base at the same memory size (RM 1024), 2 seeds each

frozen = context orders 1,4,8,12 + copy read-out + clock + seasonal memory + anticipation (no query head, no meaning memory).

| val            | weather | grid   | market | audio  | text (bits/byte) | params  | CPU sec |
|----------------|---------|--------|--------|--------|------------------|---------|---------|
| base RM1024    | -1.381  | -0.078 | -0.795 | -1.743 | 4.490            | 81,176  | ~1760   |
| full (all on)  | -1.228  | -0.020 | -0.745 | -1.648 | 4.450            | 130,116 | ~10000  |
| **frozen**     | -1.341  | -0.135 | -0.652 | -1.764 | **4.012**        | 116,814 | ~4000   |

| test           | weather | grid   | market | audio  | text   |
|----------------|---------|--------|--------|--------|--------|
| base RM1024    | -1.548  | -0.237 | -0.867 | -1.330 | 4.534  |
| full (all on)  | -1.345  | -0.102 | -0.819 | -1.180 | 4.503  |
| **frozen**     | -1.493  | -0.294 | -0.713 | -1.360 | 4.061  |

Frozen vs base: text -0.48 bits/byte (-11%, both seeds: 3.977/4.046 vs 4.562/4.419), grid and audio better;
weather slightly worse (+0.04 val, +0.055 test) and market worse (+0.14 val, +0.15 test). The query head was the only
feature that helped market. Removing query + meaning together gained far more on text (-0.44) than either alone
(-0.015, -0.077): the two interfered. Architecture frozen at this config; market and weather noted as known weaknesses.

## Noise caveat (added after runs/speed)
Repeated runs (runs/speed/SUMMARY.md) show text VAL trajectory noise of ~+-0.2 bits/byte
with 2 seeds. Only the seasonal/clock effect is clearly above noise; smaller deltas are
not established.
