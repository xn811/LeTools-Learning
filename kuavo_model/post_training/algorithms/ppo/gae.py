"""Duration-aware GAE. Lambda is defined per policy decision (action chunk)."""

from __future__ import annotations

import torch


def compute_gae(rewards, values, next_values, terminated, truncated, steps_executed,
                gamma=0.99, gae_lambda=0.95):
    tensors = (rewards, values, next_values, terminated, truncated, steps_executed)
    shape = rewards.shape
    if not shape or any(t.shape != shape for t in tensors):
        raise ValueError("GAE inputs must have matching [time, optional env] shapes")
    if (steps_executed < 1).any():
        raise ValueError("Every stored transition must execute at least one physical step")
    if not all(torch.isfinite(t).all() for t in (rewards, values, next_values)):
        raise FloatingPointError("GAE received a nonfinite reward/value")
    rewards, values, next_values = (t.float() for t in (rewards, values, next_values))
    duration_discount = torch.pow(torch.full_like(rewards, gamma), steps_executed)
    bootstrap = (~terminated.bool()).float()
    trace = (~(terminated.bool() | truncated.bool())).float()
    delta = rewards + duration_discount * bootstrap * next_values - values
    advantages = torch.empty_like(values)
    accumulator = torch.zeros_like(values[0])
    for t in range(shape[0] - 1, -1, -1):
        accumulator = delta[t] + duration_discount[t] * gae_lambda * trace[t] * accumulator
        advantages[t] = accumulator
    return advantages, advantages + values
