"""DDPM likelihood instrumentation adapted from the existing LeTools bridge.

Sampling calls the original diffusers scheduler.step verbatim. Likelihoods use
the same mean/variance; no RL-specific noise floor changes deployment sampling.
The deterministic t=0 transition has no Gaussian likelihood ratio.
"""

from __future__ import annotations

from copy import deepcopy

import torch
from torch.distributions import Normal


class DDPMSchedulerLogProb:
    def __init__(self, native_scheduler, inference_steps, device):
        from diffusers import DDPMScheduler

        if not isinstance(native_scheduler, DDPMScheduler):
            raise ValueError("v1 diffusion PPO supports native DDPM only")
        self.scheduler = deepcopy(native_scheduler)
        if self.scheduler.config.variance_type != "fixed_small":
            raise ValueError("Only native DDPM variance_type=fixed_small is supported")
        if not 2 <= inference_steps <= self.scheduler.config.num_train_timesteps:
            raise ValueError("DDPM PPO requires at least two inference steps including a stochastic transition")
        self.scheduler.set_timesteps(inference_steps, device=device)
        self.timesteps = tuple(int(t) for t in self.scheduler.timesteps.cpu())
        if self.timesteps[-1] != 0 or not any(t > 0 for t in self.timesteps):
            raise ValueError("Expected the native leading DDPM schedule ending at t=0")

    def mean_std(self, output, timestep, sample):
        scheduler = self.scheduler
        t = int(timestep)
        previous = int(scheduler.previous_timestep(t))
        alpha = scheduler.alphas_cumprod[t].to(sample)
        alpha_previous = (scheduler.alphas_cumprod[previous] if previous >= 0 else scheduler.one).to(sample)
        beta = 1 - alpha
        beta_previous = 1 - alpha_previous
        current_alpha = alpha / alpha_previous
        current_beta = 1 - current_alpha
        prediction_type = scheduler.config.prediction_type
        if prediction_type == "epsilon":
            original = (sample - beta.sqrt() * output) / alpha.sqrt()
        elif prediction_type == "sample":
            original = output
        elif prediction_type == "v_prediction":
            original = alpha.sqrt() * sample - beta.sqrt() * output
        else:
            raise ValueError(f"Unsupported DDPM prediction_type: {prediction_type}")
        if scheduler.config.thresholding:
            original = scheduler._threshold_sample(original)
        elif scheduler.config.clip_sample:
            original = original.clamp(-scheduler.config.clip_sample_range, scheduler.config.clip_sample_range)
        mean = alpha_previous.sqrt() * current_beta / beta * original
        mean = mean + current_alpha.sqrt() * beta_previous / beta * sample
        if t == 0:
            return mean, None
        variance = scheduler._get_variance(t).to(sample)
        if not torch.isfinite(variance).all() or (variance <= 0).any():
            raise FloatingPointError("Native DDPM produced an invalid stochastic variance")
        return mean, variance.sqrt()

    def draw(self, output, timestep, sample):
        next_sample = self.scheduler.step(output, int(timestep), sample).prev_sample
        mean, std = self.mean_std(output, timestep, sample)
        if std is None:
            return next_sample, torch.zeros_like(sample)
        return next_sample, Normal(mean, std).log_prob(next_sample)

    def evaluate(self, output, timestep, sample, next_sample):
        mean, std = self.mean_std(output, timestep, sample)
        if std is None:
            return output * 0, output * 0, mean, None
        distribution = Normal(mean, std)
        return distribution.log_prob(next_sample), distribution.entropy().expand_as(sample), mean, std
