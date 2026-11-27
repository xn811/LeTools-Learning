"""Independent PPO V encoder and head. No Q network or expectile update."""

from __future__ import annotations

import torch
from torch import nn


class ValueCritic(nn.Module):
    def __init__(self, adapter, hidden_dims, freeze_encoder=True):
        super().__init__()
        self.encoder, feature_dim = adapter.make_value_encoder()
        self.processors = adapter.processors
        self.freeze_encoder = bool(freeze_encoder)
        self.encoder.requires_grad_(not self.freeze_encoder)
        dims = [feature_dim, *hidden_dims, 1]
        layers = []
        for index in range(len(dims) - 1):
            layers.append(nn.Linear(dims[index], dims[index + 1]))
            if index < len(dims) - 2:
                layers.append(nn.Tanh())
        self.head = nn.Sequential(*layers)
        self.to(adapter.device)
        # Dropout/crop/BN behavior must be stable between rollout and updates.
        # eval() leaves autograd enabled for all unfrozen parameters.
        self.eval()

    def forward(self, observation):
        self.eval()
        prepared = self.processors.prepare_history(observation)
        if self.freeze_encoder:
            with torch.no_grad():
                features = self.encoder(prepared)
        else:
            features = self.encoder(prepared)
        return self.head(features).squeeze(-1)
