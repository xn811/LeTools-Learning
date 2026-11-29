"""Deployment queue shared by composite policies; raw preprocessing happens once."""

from collections import deque

from torch import nn
import torch

from .observation import ObservationHistory


def identity(value):
    return value


class ChunkDeploymentPolicy(nn.Module):
    def __init__(self, adapter):
        super().__init__()
        self.adapter = adapter
        base = getattr(adapter, "base", adapter)
        self.config = base.native.config
        self.history = ObservationHistory(adapter.spec, adapter.feature_shapes)
        self.actions = deque()

    def reset(self):
        self.adapter.reset_episode()
        self.history.frames.clear()
        self.actions.clear()

    def seed_history(self, observation):
        """Validator supplies frames preceding the next select_action call."""
        self.reset()
        for index in range(self.adapter.spec.n_obs_steps - 1):
            frame = {key: value[:, index] for key, value in observation.items()}
            self.history.frames.append(self.history._frame(frame))

    @torch.no_grad()
    def select_action(self, observation):
        if not self.history.frames:
            history = self.history.reset(observation)
        else:
            history = self.history.append(observation)
        if not self.actions:
            sample = self.adapter.sample_for_rollout(history, deterministic=True)
            self.actions.extend(sample.env_actions.unbind(dim=1))
        return self.actions.popleft()
