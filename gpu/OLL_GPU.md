# Oll on GPUs (Modal), in order

Every step is one dispatch of `.github/workflows/gpu.yml` with the `job` input below (the token is the repository
secret MODAL_TOKEN_SET). Results land on the Modal volume `oll-main` under /vol/results; the job `fetch` copies them to
runs/gpu/main/. Approximate cost at Modal's per-second prices.

| step | job input | what it decides | cost |
|---|---|---|---|
| 1 | `run:L4:audit/verify_oll.py:--device:cuda:--out:/vol/results/verify_oll_gpu.json` | claim B8: GPU == CPU (values, gradients) | < $0.2 |
| 2 | `run:H100:gpu/bench_oll.py` | events/s and memory of Oll vs a same-size transformer at 4 sizes | ~ $1 |
| 3 | `cpu:gpu/bigdata.py:/vol/big` | builds the large corpus (Monash series, FineWeb-edu) on the volume | CPU only |
| 4 | `long:H100:train_oll.py:--tag:ladder_R512:--R:512:--L:6:...:--big:/vol/big:--wt103:/vol/wt103:--out_root:/vol/oll:--ckpt_dir:/vol/ckpt:--minutes:120` | scaling ladder, one size per run (and transformers with pretrain_text.py) | from step 2 |
| 5 | `long:H100:train_oll.py:--tag:main:...` | the main run of the one model | from step 4 |
| 6 | `run:H100:eval_oll.py:--ckpt:/vol/oll/main/model.pt:--out:/vol/results/caps_main.json` and `run:L4:audit/verify_oll.py:--ckpt:/vol/oll/main/model.pt:--device:cuda:--out:/vol/results/verify_main.json` | every claim of CLAIMS.md on the one trained model | ~ $2 |
| 7 | `fetch` | copies the results into the repository | free |

Sizes and minutes for steps 4-5 are set from the measured throughput of step 2, keeping 25% of the budget in reserve.
