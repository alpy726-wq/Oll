"""Weights between pfm.oll.Oll (PyTorch) and oll_jax (JAX): the same names, the same tensors."""
import numpy as np


def from_torch(tm):
    """trainable parameters of a torch Oll -> dict name -> numpy float32"""
    return {n: p.detach().cpu().numpy().astype(np.float32) for n, p in tm.named_parameters()}


def to_torch(tm, params):
    """load JAX parameters (any array type) into a torch Oll in place"""
    import torch
    sd = tm.state_dict()
    for n, v in params.items():
        sd[n] = torch.as_tensor(np.asarray(v), dtype=sd[n].dtype)
    tm.load_state_dict(sd)
    return tm
