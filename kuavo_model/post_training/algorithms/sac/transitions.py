"""Off-policy chunk experience; no PPO values, GAE or old-policy constraints."""

from dataclasses import dataclass, field

import torch

from ...common.transitions import cpu_snapshot


@dataclass
class SACTransition:
    observation: dict
    next_observation: dict
    actions: torch.Tensor
    reward: float
    terminated: bool
    truncated: bool
    steps_executed: int
    context: dict = field(default_factory=dict)
    next_context: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    def snapshot(self):
        return {key: cpu_snapshot(value) for key, value in vars(self).items()}


class SACCollection:
    def __init__(self, policy_version):
        self.policy_version = policy_version
        self.transitions = []

    def __len__(self):
        return len(self.transitions)

    def append(self, transition):
        if transition.steps_executed <= 0:
            raise ValueError("SAC replay requires a nonempty executed chunk")
        self.transitions.append(transition)

    def merge_late_boundary(self, result, gamma, episode_start):
        if len(self.transitions) <= episode_start:
            raise RuntimeError("A zero-step terminal has no preceding transition in this episode")
        previous = self.transitions[-1]
        previous.reward += gamma**previous.steps_executed * result.reward
        previous.terminated, previous.truncated = result.terminated, result.truncated
        previous.next_observation = result.observation

    def payload(self):
        return [row.snapshot() for row in self.transitions]
