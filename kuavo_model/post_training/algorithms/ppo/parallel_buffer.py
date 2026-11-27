"""Keep per-environment GAE separate, then normalize advantages globally."""

import torch

from .rollout_buffer import RolloutBuffer
from ...common.observation import concatenate_observations
from ...common.transitions import PolicySample


class ParallelRolloutBuffer:
    def __init__(self, policy_version, num_envs):
        self.policy_version = policy_version
        self.buffers = [RolloutBuffer(policy_version) for _ in range(num_envs)]

    def __len__(self):
        return sum(len(buffer) for buffer in self.buffers)

    def batch(self, gamma, gae_lambda, normalize_advantage):
        batches = [buffer.batch(gamma, gae_lambda, False) for buffer in self.buffers if len(buffer)]
        if not batches:
            raise RuntimeError("Empty parallel rollout")
        result = {
            "observation": concatenate_observations([batch["observation"] for batch in batches]),
            "sample": PolicySample.concatenate([batch["sample"] for batch in batches]),
            **{key: torch.cat([batch[key] for batch in batches]) for key in
               ("old_values", "advantages", "value_targets")},
        }
        advantage = result["advantages"]
        if normalize_advantage and advantage.numel() > 1:
            result["advantages"] = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
        return result

    def payload(self):
        return [{"env_id": index, **row} for index, buffer in enumerate(self.buffers) for row in buffer.payload()]
