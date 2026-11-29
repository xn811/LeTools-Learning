"""Compose in native normalized coordinates, then use native postprocessing once."""

import torch
from torch import nn

from ..common.distributions import dimension_vector


class ActionComposer(nn.Module):
    def __init__(self, dimension, settings, device):
        super().__init__()
        self.register_buffer(
            "scale",
            dimension_vector(
                settings["scale"], dimension, device=device, name="residual.scale", positive=True
            ),
        )
        low, high = settings["action_low"], settings["action_high"]
        if (low is None) != (high is None):
            raise ValueError("Residual action bounds must be supplied together")
        self.register_buffer(
            "low",
            None
            if low is None
            else dimension_vector(low, dimension, device=device, name="residual.action_low"),
        )
        self.register_buffer(
            "high",
            None
            if high is None
            else dimension_vector(high, dimension, device=device, name="residual.action_high"),
        )
        if self.low is not None and (self.low >= self.high).any():
            raise ValueError("Residual action_low must be below action_high")

    def forward(self, base_chunk, residual):
        if base_chunk.shape != residual.shape:
            raise ValueError("Base and residual chunk shapes must match")
        command = base_chunk + self.scale * residual
        if self.low is not None:
            command = torch.maximum(torch.minimum(command, self.high), self.low)
        return command
