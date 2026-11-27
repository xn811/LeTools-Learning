"""A single-policy-version on-policy buffer, separate from future SAC replay."""

from __future__ import annotations

import torch

from ...common.observation import concatenate_observations
from ...common.transitions import PolicySample, Transition, cpu_snapshot
from .gae import compute_gae


class RolloutBuffer:
    def __init__(self, policy_version):
        self.policy_version = int(policy_version)
        self.transitions: list[Transition] = []

    def __len__(self):
        return len(self.transitions)

    def append(self, transition):
        if transition.sample.policy_version != self.policy_version:
            raise ValueError("Behavior policy changed during rollout collection")
        if transition.sample.env_actions.shape[0] != 1:
            raise ValueError("The v1 collector supports one environment")
        if not 1 <= transition.steps_executed <= transition.sample.env_actions.shape[1]:
            raise ValueError("Invalid executed action prefix")
        transition.observation = cpu_snapshot(transition.observation)
        transition.sample = transition.sample.cpu()
        transition.info = cpu_snapshot(transition.info)
        self.transitions.append(transition)

    def merge_late_boundary(self, result, gamma, episode_start, next_value):
        """Attach a delayed success/time cutoff before any new action was sent."""
        if len(self.transitions) <= episode_start:
            raise RuntimeError("Episode ended before it executed any policy action")
        last = self.transitions[-1]
        if last.terminated or last.truncated:
            raise RuntimeError("Cannot attach an asynchronous success across an episode boundary")
        last.reward += gamma ** last.steps_executed * result.reward
        last.terminated = result.terminated
        last.truncated = result.truncated
        last.next_value = float(next_value)
        last.info["late_boundary"] = result.info

    def batch(self, gamma, gae_lambda, normalize_advantage):
        if not self.transitions:
            raise RuntimeError("Empty on-policy rollout")
        if not (self.transitions[-1].terminated or self.transitions[-1].truncated):
            raise RuntimeError("v1 updates only after the final collected episode has ended")
        def field(name, dtype=torch.float32):
            return torch.tensor([getattr(t, name) for t in self.transitions], dtype=dtype)

        old_values = field("value")
        advantages, targets = compute_gae(
            field("reward"), old_values, field("next_value"),
            field("terminated", torch.bool), field("truncated", torch.bool),
            field("steps_executed", torch.int64), gamma, gae_lambda,
        )
        # Compute the regression targets before normalizing actor advantages.
        if normalize_advantage and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return {
            "observation": concatenate_observations([t.observation for t in self.transitions]),
            "sample": PolicySample.concatenate([t.sample for t in self.transitions]),
            "old_values": old_values, "advantages": advantages, "value_targets": targets,
        }

    def payload(self):
        return [{"observation": t.observation, "sample": vars(t.sample),
                 **{k: getattr(t, k) for k in ("reward", "value", "next_value",
                      "terminated", "truncated", "steps_executed", "info")}} for t in self.transitions]


def minibatch(batch, indices):
    return {
        "observation": {k: v[indices] for k, v in batch["observation"].items()},
        "sample": batch["sample"].select(indices),
        **{k: batch[k][indices] for k in ("old_values", "advantages", "value_targets")},
    }
