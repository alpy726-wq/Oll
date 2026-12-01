# Trunk extensions at equal data (30M events, ~19.3 MB of text, ~300k parameters, 2 seeds each)

Same data mix (55% WikiText-103, books, weather, electricity, markets, speech), same schedule, width R set so that every
variant has ~285-310k parameters. Held-out WikiText-103 bits/byte (lower is better); v4 validation per domain
(nats per event for sensors, bits/byte for book text; lower is better).

| variant | R | params | WikiText s0 / s1 | mean | weather | grid | market | audio | books |
|---|---|---|---|---|---|---|---|---|---|
| base (paper trunk) | 144 | 285k | 2.383 / 2.425 | 2.404 | -1.47 / -1.45 | -0.03 / -0.12 | -0.56 / -0.53 | -1.88 / -1.93 | 2.58 / 2.60 |
| + channel MLP (x1) | 96 | 293k | 2.253 / 2.232 | **2.243** | -1.31 / -1.31 | -0.11 / -0.12 | -0.42 / -0.33 | -1.85 / -1.84 | 2.46 / 2.47 |
| + phase attention (every block) | 104 | 294k | 2.339 / 2.307 | 2.323 | -1.33 / -1.35 | -0.14 / -0.07 | -0.23 / -0.35 | -1.88 / -1.88 | 2.57 / 2.52 |
| + own clock + MLP + attention | 80 | 309k | 2.239 / 2.239 | 2.239 | -1.24 / -1.23 | -0.11 / -0.13 | -0.43 / -0.32 | -1.81 / -1.81 | 2.47 / 2.46 |
| + own clock (selective) | 136 | 294k | not finished (slowest variant) | | | | | | |
| same-size transformer, same text bytes | | 298k | 2.83 (interpolated) | | | | | | |

Findings
1. Language: the channel MLP lowers WikiText bits/byte by 0.16 (seed spread 0.02-0.04); phase attention by 0.08.
   With the MLP present, adding attention and the own clock at this budget gives no further gain (2.239 vs 2.243).
2. Sensors: at a fixed parameter budget every extension costs width R (fewer prime frequencies), and the continuous
   domains get worse (weather +0.15-0.2, markets +0.1-0.3 nats). The trade-off is real; it does not concern the TPU
   pretraining, which is text only (English, mathematics, code).
3. Every variant is far ahead of the same-size transformer at the same bytes of text (2.24-2.40 vs 2.83).

Decision for the text model (oll_jax/train_sizes.py FEATURES): channel MLP x1 and phase attention in every block, as
measured. The own clock is left out: no measured gain, and it forces the slow scan path. Sensor models keep the paper
trunk (wider R) until a sensor-specific comparison says otherwise.
