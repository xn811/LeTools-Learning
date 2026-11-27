"""Optimizer ownership and finite-gradient checks shared by both actors."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parameters_from_groups(groups):
    parameters, seen = [], set()
    for group in groups:
        for parameter in group["params"]:
            if id(parameter) in seen:
                raise ValueError("A parameter appears in more than one optimizer group")
            seen.add(id(parameter))
            if parameter.requires_grad:
                parameters.append(parameter)
    if not parameters:
        raise ValueError("No trainable parameters")
    return parameters


def backward_step(loss, optimizer, parameters, max_grad_norm):
    if loss.ndim != 0 or not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite or nonscalar optimization loss: {loss.detach()}")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        parameters, max_grad_norm, error_if_nonfinite=True
    )
    optimizer.step()
    return float(norm.detach().cpu())


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])
