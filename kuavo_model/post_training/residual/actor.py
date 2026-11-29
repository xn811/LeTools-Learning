"""A zero-mean residual actor; exploration does not modify the frozen base."""

import math

import torch
from torch import nn

from ..common.distributions import SquashedGaussian


class ResidualActor(nn.Module):
    def __init__(self, feature_dim, steps, action_dim, settings):
        super().__init__()
        self.shape = (steps, action_dim)
        dims = [feature_dim + steps * action_dim, *settings["hidden_dims"]]
        layers = []
        for source, target in zip(dims, dims[1:]):
            layers.extend((nn.Linear(source, target), nn.LayerNorm(target), nn.Tanh()))
        self.network = nn.Sequential(*layers)
        size = math.prod(self.shape)
        self.mean = nn.Linear(dims[-1], size)
        self.log_std = nn.Linear(dims[-1], size)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, settings["log_std_init"])
        self.std_limits = (settings["log_std_min"], settings["log_std_max"])

    def forward(self, features, base_chunk):
        hidden = self.network(torch.cat((features, base_chunk.flatten(1)), dim=-1))
        mean = self.mean(hidden).reshape(-1, *self.shape)
        log_std = self.log_std(hidden).clamp(*self.std_limits).reshape_as(mean)
        return SquashedGaussian(mean, log_std)
