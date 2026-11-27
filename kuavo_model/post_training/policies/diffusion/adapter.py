"""Native LeRobot actor + RL-100-style denoising transition records."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from ..base_adapter import PolicyAdapter
from ...common.interfaces import PolicyCapabilities
from ...common.transitions import PolicySample, ProbabilityTerm
from .scheduler_logprob import DDPMSchedulerLogProb


def model_batch(prepared, image_keys):
    batch = dict(prepared)
    batch["observation.images"] = torch.stack([batch[k] for k in image_keys], dim=-4)
    return batch


class DiffusionValueEncoder(nn.Module):
    """Copy only the RGB encoder; reuse the native conditioning implementation."""

    def __init__(self, diffusion, image_keys):
        super().__init__()
        self.config = deepcopy(diffusion.config)
        self.rgb_encoder = deepcopy(diffusion.rgb_encoder)
        self.image_keys = image_keys
        self._conditioning_impl = type(diffusion)._prepare_global_conditioning
        encoder = self.rgb_encoder[0] if isinstance(self.rgb_encoder, nn.ModuleList) else self.rgb_encoder
        self.output_dim = self.config.n_obs_steps * (
            self.config.robot_state_feature.shape[0] + len(image_keys) * encoder.feature_dim
        )

    def forward(self, prepared):
        return self._conditioning_impl(self, model_batch(prepared, self.image_keys))


class DiffusionAdapter(PolicyAdapter):
    capabilities = PolicyCapabilities(
        action_chunk_log_prob=False, denoising_step_log_prob=True,
        reparameterized_sampling=False, deterministic_deployment=False,
    )

    def __init__(self, cfg):
        super().__init__(cfg)
        diffusion = self.native.diffusion
        if not callable(getattr(diffusion, "_prepare_global_conditioning", None)):
            raise TypeError("The pinned LeRobot DiffusionModel must expose _prepare_global_conditioning")
        if str(self.native.config.noise_scheduler_type) != "DDPM":
            raise ValueError("DDIM/flow checkpoints require their own native sampling adapters")
        self.scheduler = DDPMSchedulerLogProb(
            diffusion.noise_scheduler, int(diffusion.num_inference_steps), self.device
        )
        diffusion.rgb_encoder.requires_grad_(not cfg["policy"]["freeze_encoder"])
        if cfg["ppo"]["reference_coef"] > 0:
            self.reference = deepcopy(self.native).eval().requires_grad_(False)
        self.logprob_scope = cfg["ppo"]["diffusion_logprob_scope"]
        self.native.eval()

    def _condition(self, prepared, policy=None):
        return (policy or self.native).diffusion._prepare_global_conditioning(
            model_batch(prepared, self.spec.image_keys)
        )

    def _reduce(self, tensor):
        if self.logprob_scope == "executed_chunk":
            tensor = tensor[:, self.spec.action_slice]
        return tensor.flatten(1).sum(-1)

    def get_parameter_groups(self, actor_lr):
        return self._parameter_groups(self.native.diffusion.rgb_encoder.parameters(), actor_lr)

    @torch.no_grad()
    def sample_for_rollout(self, observation, deterministic=False, policy_version=0):
        batch_size = observation["observation.state"].shape[0]
        if batch_size < 1:
            raise ValueError("Cannot sample an empty observation batch")
        if batch_size > 1:
            # Collection uses one environment. Keep each sample's CNN/UNet
            # evaluation shape identical when using the batched public API too.
            return PolicySample.concatenate([
                self.sample_for_rollout(
                    {key: value[i:i + 1] for key, value in observation.items()},
                    deterministic=deterministic, policy_version=policy_version,
                ) for i in range(batch_size)
            ])
        # Native DDPM remains stochastic even during evaluation; deterministic
        # does not replace the native scheduler with a mean sampler.
        self.native.eval()
        prepared = self.prepare_observation(observation)
        condition = self._condition(prepared)
        sample = torch.randn(
            condition.shape[0], self.spec.horizon, self.spec.action_dim,
            device=self.device, dtype=next(self.native.parameters()).dtype,
        )
        chain, probabilities = [sample], []
        for t in self.scheduler.timesteps:
            timesteps = torch.full((sample.shape[0],), t, device=self.device, dtype=torch.long)
            output = self.native.diffusion.unet(sample, timesteps, global_cond=condition)
            sample, log_prob = self.scheduler.draw(output, t, sample)
            chain.append(sample)
            probabilities.append(self._reduce(log_prob))
        times = torch.tensor(self.scheduler.timesteps, device=self.device).unsqueeze(0).expand(sample.shape[0], -1)
        return PolicySample(
            env_actions=self.processors.to_environment(sample[:, self.spec.action_slice]),
            model_actions=sample,
            old_log_prob=torch.stack(probabilities, dim=1),
            term_mask=times > 0,
            auxiliary={"chain": torch.stack(chain, dim=1), "timesteps": times.clone()},
            policy_version=policy_version,
        )

    def evaluate_log_prob(self, observation, sample, term_index):
        batch_size = observation["observation.state"].shape[0]
        if batch_size < 1 or sample.env_actions.shape[0] != batch_size:
            raise ValueError("Observation and behavior-sample batch sizes must match and be nonempty")
        if batch_size == 1:
            return self._evaluate_log_prob_batch(observation, sample, term_index)
        # Small DDPM variances amplify batch-dependent floating-point changes
        # into noticeable log-ratio errors. Replay the same per-environment
        # network shape used during collection, including WITH autograd enabled.
        # The caller still forms one minibatch loss and one optimizer step.
        terms = [self._evaluate_log_prob_batch(
            {key: value[i:i + 1] for key, value in observation.items()},
            sample.select(slice(i, i + 1)), term_index,
        ) for i in range(batch_size)]
        return ProbabilityTerm(
            torch.cat([term.log_prob for term in terms]),
            torch.cat([term.entropy for term in terms]),
            torch.cat([term.reference_penalty for term in terms]),
        )

    def _evaluate_log_prob_batch(self, observation, sample, term_index):
        """Raw native batching; B>1 is used only by the numerical diagnostic."""
        self.native.eval()
        prepared = self.prepare_observation(observation)
        times = sample.auxiliary["timesteps"][:, term_index]
        if not torch.all(times == self.scheduler.timesteps[term_index]):
            raise ValueError("Rollout denoising schedule differs from the active native scheduler")
        t = int(self.scheduler.timesteps[term_index])
        chain = sample.auxiliary["chain"]
        current, following = chain[:, term_index].to(self.device), chain[:, term_index + 1].to(self.device)
        output = self.native.diffusion.unet(current, times.to(self.device), global_cond=self._condition(prepared))
        log_prob, entropy, mean, std = self.scheduler.evaluate(output, t, current, following)
        penalty = torch.zeros(current.shape[0], device=self.device)
        if self.reference is not None and std is not None:
            with torch.no_grad():
                reference_output = self.reference.diffusion.unet(
                    current, times.to(self.device), global_cond=self._condition(prepared, self.reference)
                )
                reference_mean, _ = self.scheduler.mean_std(reference_output, t, current)
            penalty = self._reduce(0.5 * ((mean - reference_mean) / std).square())
        return ProbabilityTerm(self._reduce(log_prob), self._reduce(entropy), penalty)

    def make_value_encoder(self):
        encoder = DiffusionValueEncoder(self.native.diffusion, self.spec.image_keys)
        return encoder, encoder.output_dim
