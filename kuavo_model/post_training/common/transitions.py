"""Rollouts retain the behavior sample, not a resampled action at update time."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


def tree_map(function, value):
    if isinstance(value, torch.Tensor):
        return function(value)
    if isinstance(value, dict):
        return {key: tree_map(function, item) for key, item in value.items()}
    if isinstance(value, list):
        return [tree_map(function, item) for item in value]
    if isinstance(value, tuple):
        return tuple(tree_map(function, item) for item in value)
    return value


def cpu_snapshot(value):
    return tree_map(lambda x: x.detach().cpu().clone(), value)


@dataclass
class PolicySample:
    env_actions: torch.Tensor                 # [batch, planned control steps, action dim]
    model_actions: torch.Tensor               # normalized model-space sample
    old_log_prob: torch.Tensor                # [batch, probability terms]
    term_mask: torch.Tensor                   # excludes deterministic DDPM transitions
    auxiliary: dict[str, torch.Tensor] = field(default_factory=dict)
    policy_version: int = 0

    def map(self, function) -> "PolicySample":
        return PolicySample(*(tree_map(function, x) for x in (
            self.env_actions, self.model_actions, self.old_log_prob, self.term_mask,
            self.auxiliary)), policy_version=self.policy_version)

    def cpu(self) -> "PolicySample":
        return self.map(lambda x: x.detach().cpu().clone())

    def select(self, indices) -> "PolicySample":
        return self.map(lambda x: x[indices])

    @classmethod
    def concatenate(cls, samples: list["PolicySample"]) -> "PolicySample":
        versions = {s.policy_version for s in samples}
        if len(versions) != 1:
            raise ValueError("An on-policy rollout cannot mix policy versions")
        return cls(
            env_actions=torch.cat([s.env_actions for s in samples]),
            model_actions=torch.cat([s.model_actions for s in samples]),
            old_log_prob=torch.cat([s.old_log_prob for s in samples]),
            term_mask=torch.cat([s.term_mask for s in samples]),
            auxiliary={k: torch.cat([s.auxiliary[k] for s in samples]) for k in samples[0].auxiliary},
            policy_version=samples[0].policy_version,
        )


@dataclass
class ProbabilityTerm:
    log_prob: torch.Tensor                    # [batch]
    entropy: torch.Tensor                    # [batch]
    reference_penalty: torch.Tensor           # DDPM conditional Gaussian KL


@dataclass
class StepResult:
    observation: dict[str, torch.Tensor]
    reward: float                            # internally discounted sum
    terminated: bool
    truncated: bool
    steps_executed: int
    info: dict[str, Any]


@dataclass
class Transition:
    observation: dict[str, torch.Tensor]
    sample: PolicySample
    reward: float
    value: float
    next_value: float
    terminated: bool
    truncated: bool
    steps_executed: int
    info: dict[str, Any] = field(default_factory=dict)
