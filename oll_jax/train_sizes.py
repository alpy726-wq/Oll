"""Model sizes and the one feature set used for TPU pretraining (shared by train.py, check.py, sft.py)."""
import torch
from pfm.oll import Oll
from pfm.realworld import STREAMS_REAL

SIZES = {  # R, L
    "xs": (128, 4), "s": (512, 6), "m": (768, 8), "l": (1024, 8), "xl": (1024, 12), "xxl": (1536, 12)}
# trunk: channel MLP x1 and phase attention in every block (runs/pretrain/oll/TRUNK_ABLATION.md);
# memory: decided in runs/pretrain/oll/MEMORY_DECISION.md
FEATURES = dict(RM=4096, orders="1,4,8,12,16,24", heads=2, halflife=8000.0, mlp=1, attn_every=1, slow_in_trunk=False)


def build(size, RM=None, orders=None, heads=None, halflife=None, mlp=None, attn_every=None, seed=0, slow_in_trunk=None):
    f = dict(FEATURES)
    for k, v in dict(RM=RM, orders=orders, heads=heads, halflife=halflife, mlp=mlp, attn_every=attn_every, slow_in_trunk=slow_in_trunk).items():
        if v is not None:
            f[k] = v
    R, L = SIZES[size]
    torch.manual_seed(seed)
    return Oll(STREAMS_REAL, R=R, L=L, M=8, RM=f["RM"], mem_orders=tuple(int(v) for v in str(f["orders"]).split(",")),
               mem_heads=f["heads"], head_halflife=(float(f["halflife"]),) * (f["heads"] - 1), mlp=f["mlp"],
               attn_every=f["attn_every"], anchor=True, seed=seed, slow_in_trunk=f["slow_in_trunk"])
