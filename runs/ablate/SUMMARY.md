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
