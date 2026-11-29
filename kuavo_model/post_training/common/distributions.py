"""Explicit action distributions; entropy is always labelled by its coordinate space."""

from dataclasses import dataclass
import math

import torch
from torch.distributions import Normal
from torch.nn import functional as F


def event_sum(value):
    return value.flatten(1).sum(-1)


def tanh_log_jacobian(latent, scale=1.0):
    scale = torch.as_tensor(scale, dtype=latent.dtype, device=latent.device)
    return event_sum(scale.log() + 2 * (math.log(2) - latent - F.softplus(-2 * latent)))


class SquashedGaussian:
    def __init__(self, mean, log_std, scale=1.0):
        self.normal = Normal(mean, log_std.exp().expand_as(mean))
        self.scale = torch.as_tensor(scale, dtype=mean.dtype, device=mean.device)
        if not torch.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError("Distribution scale must be finite and positive")

    def sample(self, deterministic=False):
        latent = self.normal.mean if deterministic else self.normal.rsample()
        action = self.scale * latent.tanh()
        return action, self.log_prob(latent), latent

    def log_prob(self, latent):
        return event_sum(self.normal.log_prob(latent)) - tanh_log_jacobian(latent, self.scale)


@dataclass
class ActorDraw:
    actions: torch.Tensor
    entropy: torch.Tensor
    entropy_kind: str


def dimension_vector(value, dimension, *, device, name, positive=False):
    vector = torch.as_tensor(value, dtype=torch.float32, device=device)
    if vector.ndim == 0:
        vector = vector.expand(dimension).clone()
    if vector.shape != (dimension,) or not torch.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite scalar or action-dimension vector")
    if positive and (vector <= 0).any():
        raise ValueError(f"{name} must be positive")
    return vector
