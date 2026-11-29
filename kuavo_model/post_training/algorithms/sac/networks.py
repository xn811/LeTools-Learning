"""Independent twin Q encoder/heads and a positive learned temperature."""

from copy import deepcopy
import math

import torch
from torch import nn


class TwinQCritic(nn.Module):
    def __init__(self, adapter, settings):
        super().__init__()
        self.encoder, feature_dim = adapter.make_value_encoder()
        self.processors = adapter.processors
        self.freeze_encoder = settings["freeze_encoder"]
        self.encoder.requires_grad_(not self.freeze_encoder)
        self.action_shape = tuple(adapter.critic_action_shape)
        dims = [feature_dim + math.prod(self.action_shape), *settings["hidden_dims"], 1]
        self.heads = nn.ModuleList()
        for _ in range(2):
            layers = []
            for index, (source, target) in enumerate(zip(dims, dims[1:])):
                layers.append(nn.Linear(source, target))
                if index < len(dims) - 2:
                    layers.extend((nn.LayerNorm(target), nn.Tanh()))
            self.heads.append(nn.Sequential(*layers))
        self.to(adapter.device).eval()

    def forward(self, observation, actions):
        if tuple(actions.shape[1:]) != self.action_shape:
            raise ValueError("Q action shape differs from the policy action definition")
        prepared = self.processors.prepare_history(observation)
        if self.freeze_encoder:
            with torch.no_grad():
                features = self.encoder(prepared)
        else:
            features = self.encoder(prepared)
        inputs = torch.cat((features, actions.flatten(1)), dim=-1)
        return torch.stack([head(inputs).squeeze(-1) for head in self.heads])

    def target_copy(self):
        return deepcopy(self).requires_grad_(False).eval()


class Temperature(nn.Module):
    def __init__(self, initial, device):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.tensor(math.log(initial), device=device))

    def forward(self):
        return self.log_alpha.exp()

    def loss(self, entropy, target):
        # Gradient descent increases alpha when entropy is below its target.
        return self() * (entropy.detach().mean() - target)
