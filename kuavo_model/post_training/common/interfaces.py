"""Capability declarations inspected before connecting to an environment."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyCapabilities:
    action_chunk_log_prob: bool
    denoising_step_log_prob: bool
    reparameterized_sampling: bool
    deterministic_deployment: bool
    native_checkpoint_export: bool = True
    batched_sampling: bool = True
    trainable_entropy: bool = False
    composite_checkpoint_export: bool = False
