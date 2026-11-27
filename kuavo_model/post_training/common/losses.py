"""Small value-loss primitives. Actor objectives belong to algorithms/ppo."""

import torch


def value_regression_loss(predicted, targets, old_values, clip=None):
    squared = (predicted - targets.detach()).square()
    if clip is not None:
        clipped = old_values + (predicted - old_values).clamp(-clip, clip)
        squared = torch.maximum(squared, (clipped - targets.detach()).square())
    return squared.mean()
