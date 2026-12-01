# The one model (Oll): results

Held-out WikiText-103 bits/byte (64 fixed windows, lower is better); the transformer column is the same-size
transformer trained on the same number of text bytes (mean of 2 seeds; Oll's bytes include book text, which favours
the transformer).

| run | params | text read (MB) | Oll bpb | transformer bpb at same bytes | C4 |
|---|---|---|---|---|---|
| oll_h1_s0 (running) | 233k | 25.7 | 2.321 | 2.653 (2.643-2.663) | PASS |
| oll_h1_s1 (running) | 233k | 28.7 | 2.253 | 2.581 (2.570-2.591) | PASS |
| oll_h2c_s0 (running) | 233k | 18.1 | 2.980 | 2.910 (2.899-2.921) | FAIL |
| oll_h2c_s1 (running) | 233k | 18.4 | 2.865 | 2.894 (2.883-2.904) | PASS |
| oll_h2w_R256_s0 (running) | 793k | 13.1 | 3.011 | 3.208 (3.187-3.228) | PASS |
| oll_h2w_s0 (running) | 233k | 22.1 | 2.871 | 2.753 (2.744-2.762) | FAIL |
| oll_h2w_s1 (running) | 233k | 18.5 | 2.955 | 2.889 (2.879-2.899) | FAIL |
