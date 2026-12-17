# SPDX-License-Identifier: Apache-2.0
"""Online PPO for direct-action policies.

The advantage calculation generalizes RL-100's compute_gae_per_env to the
actual duration of each executed action block. The policy ratio is evaluated
on the executed prefix, using the chunk ratio from dp_align_update_no_share
without requiring a denoising scheduler.
"""

from __future__ import annotations

import math
import random
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from lerobot.utils.constants import OBS_STATE
from torch import nn
from torch.distributions import Normal

from .act import ACT_ENSEMBLE, NativeACT, ensemble_features, validate_ensemble_context


class ACTActor(NativeACT):
    state_file = "post_train_state.pt"

    def __init__(self, checkpoint: Path, device: str, initial_std: float):
        super().__init__(checkpoint, device)
        self.log_std = nn.Parameter(
            torch.full(
                (self.action_dim,), initial_std, device=self.native.config.device
            ).log()
        )

    def distribution(self, batch: dict) -> Normal:
        return Normal(self.action_mean(batch), self._action_std())

    def _action_std(self) -> torch.Tensor:
        return self.log_std.clamp(-6.0, 0.0).exp()

    @torch.no_grad()
    def action_entropy(self) -> float:
        """Joint entropy of one normalized action vector."""
        scale = self._action_std()
        return Normal(torch.zeros_like(scale), scale).entropy().sum().item()

    @torch.no_grad()
    def sample(self, observation: dict, deterministic: bool = False):
        mean = self.rollout_mean(self.prepare([observation]))
        distribution = Normal(mean, self._action_std())
        action = distribution.mean if deterministic else distribution.sample()
        old_logprob = distribution.log_prob(action).sum(-1)
        physical = self.postprocess(action).squeeze(0).detach().cpu().numpy()
        return physical, action[0].cpu(), old_logprob[0].cpu()

    def evaluate_actions(
        self, batch: dict, actions: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        distribution = self.distribution(batch)
        per_step = distribution.log_prob(actions).sum(-1)
        return per_step.masked_fill(~mask, 0).sum(-1)


class ACTValue(nn.Module):
    """Independent critic initialized from the ACT visual backbone."""

    def __init__(self, actor: ACTActor):
        super().__init__()
        self.images = actor.images
        self.backbone = deepcopy(actor.native.model.backbone).requires_grad_(True)
        visual_size = actor.native.model.encoder_img_feat_input_proj.in_channels
        state_size = actor.native.config.robot_state_feature.shape[0]
        self.history_steps, history_width = actor.ensemble_shape
        features = visual_size * len(self.images) + state_size
        features += self.history_steps * history_width
        self.head = nn.Sequential(
            nn.Linear(features, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.to(actor.log_std.device)

    def forward(self, batch: dict) -> torch.Tensor:
        visual = [
            self.backbone(batch[name])["feature_map"].mean(dim=(-2, -1))
            for name in self.images
        ]
        features = [
            *visual,
            batch[OBS_STATE],
            *ensemble_features(batch, self.history_steps),
        ]
        return self.head(torch.cat(features, dim=-1)).squeeze(-1)


def chunk_gae(rewards, durations, values, gamma, gae_lambda, terminated):
    """GAE for one complete episode. values includes the final observation."""
    advantages = torch.empty_like(values[:-1])
    next_advantage = values.new_zeros(())
    for index in reversed(range(len(rewards))):
        discount = gamma ** durations[index]
        # A timeout bootstraps from its final observation. Neither outcome
        # carries GAE into the next reset.
        bootstrap = values[index + 1]
        if terminated and index == len(rewards) - 1:
            bootstrap = values.new_zeros(())
        residual = rewards[index] + discount * bootstrap - values[index]
        next_advantage = residual + discount * gae_lambda * next_advantage
        advantages[index] = next_advantage
    return advantages, advantages + values[:-1]


def _batches(indices, size, shuffle=False):
    indices = list(indices)
    if shuffle:
        random.shuffle(indices)
    for start in range(0, len(indices), size):
        yield indices[start : start + size]


def _mean(values):
    return sum(values) / len(values) if values else None


class OnlinePPO:
    """Actor and critic operate on the same observations with separate weights."""

    def __init__(self, actor, critic, config):
        self.actor = actor.eval()
        self.critic = critic
        self.consumed_episodes = []
        self.config = config
        self.device = next(actor.parameters()).device
        self.actor_parameters = [
            parameter for parameter in actor.parameters() if parameter.requires_grad
        ]
        self.actor_optimizer = torch.optim.Adam(
            self.actor_parameters, lr=float(config["actor_lr"])
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=float(config["critic_lr"])
        )

    def logprob(self, observations, transitions):
        samples = torch.stack([item.actions for item in transitions]).to(self.device)
        lengths = samples.new_tensor(
            [len(item.rewards) for item in transitions], dtype=torch.long
        )
        mask = (
            torch.arange(samples.shape[1], device=self.device)[None, :]
            < lengths[:, None]
        )
        return self.actor.evaluate_actions(observations, samples, mask)

    @torch.no_grad()
    def prepare_episode(self, episode):
        if (
            episode.outcome not in {"success", "failure", "timeout"}
            or not episode.transitions
        ):
            raise ValueError(f"Unusable episode {episode.episode_id}")
        transitions = episode.transitions
        for item in transitions:
            if not 0 < len(item.rewards) <= self.actor.exec_steps:
                raise ValueError(
                    f"Invalid executed chunk length in {episode.episode_id}"
                )
            if tuple(item.actions.shape) != (
                self.actor.exec_steps,
                self.actor.action_dim,
            ):
                raise ValueError(
                    f"Invalid sampled action shape in {episode.episode_id}"
                )
            if not all(
                math.isfinite(value) for value in [item.old_logprob, *item.rewards]
            ):
                raise ValueError(
                    f"Nonfinite reward or log-prob in {episode.episode_id}"
                )
        observations = [item.observation for item in transitions] + [
            episode.final_observation
        ]
        if self.actor.ensemble_shape[0]:
            for observation in observations:
                validate_ensemble_context(
                    observation.get(ACT_ENSEMBLE), self.actor.ensemble_shape
                )
        values = []
        size = self.config["minibatch_size"]
        for indices in _batches(range(len(observations)), size):
            batch = self.actor.prepare([observations[index] for index in indices])
            values.append(self.critic(batch))
            rollout_indices = [index for index in indices if index < len(transitions)]
            if rollout_indices:
                items = [transitions[index] for index in rollout_indices]
                old = values[-1].new_tensor([item.old_logprob for item in items])
                actual = self.logprob(
                    {key: value[: len(items)] for key, value in batch.items()}, items
                )
                if not torch.allclose(actual, old, rtol=0.0, atol=0.02):
                    drift = (actual - old).abs().max().item()
                    raise ValueError(
                        f"Behavior log-prob mismatch in {episode.episode_id}: {drift:.4g}"
                    )
        values = torch.cat(values)
        if not torch.isfinite(values).all():
            raise ValueError(f"Nonfinite critic prediction in {episode.episode_id}")
        gamma = float(self.config["gamma"])
        rewards = [
            sum(gamma**step * reward for step, reward in enumerate(item.rewards))
            for item in transitions
        ]
        durations = [len(item.rewards) for item in transitions]
        return chunk_gae(
            rewards,
            durations,
            values,
            gamma,
            float(self.config["gae_lambda"]),
            episode.outcome != "timeout",
        )

    @property
    def episodes_seen(self) -> int:
        return len(self.consumed_episodes)

    def update(self, episodes) -> dict:
        ids = [episode.episode_id for episode in episodes]
        if len(set(ids)) != len(ids) or set(ids).intersection(self.consumed_episodes):
            raise ValueError(
                "This checkpoint has already consumed at least one rollout in the batch"
            )
        metrics = train_online_ppo(self, episodes)
        self.consumed_episodes.extend(ids)
        return metrics

    def checkpoint_state(self, directory: Path) -> dict:
        return {
            "consumed_episodes": self.consumed_episodes,
            "log_std": self.actor.log_std.detach().cpu(),
            "learner": self.state_dict(),
        }

    def restore_checkpoint(self, state: dict, directory: Path) -> None:
        self.consumed_episodes = list(state["consumed_episodes"])
        self.load_state_dict(state["learner"])

    def state_dict(self):
        return {
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }

    def load_state_dict(self, state):
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic.load_state_dict(state["critic"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])


def train_online_ppo(learner: OnlinePPO, episodes) -> dict:
    """Consume one batch of complete rollouts from a single behavior policy."""
    if not episodes:
        raise ValueError("PPO requires at least one valid episode")
    learner.actor.eval()
    learner.critic.eval()
    transitions, advantages, targets, successes = [], [], [], []
    episode_returns = []
    success_episodes = 0
    for episode in episodes:
        advantage, target = learner.prepare_episode(episode)
        episode_returns.append(sum(sum(item.rewards) for item in episode.transitions))
        if episode.outcome == "success":
            success_episodes += 1
            successes.extend(
                range(len(transitions), len(transitions) + len(episode.transitions))
            )
        transitions.extend(episode.transitions)
        advantages.append(advantage)
        targets.append(target)
    targets = torch.cat(targets)
    advantages = torch.cat(advantages)
    if len(successes) > 1:
        scale = advantages[successes].square().mean().sqrt().clamp_min(1e-6)
        # Scale the successful subset without changing the sign of its advantages.
        advantages = advantages / scale

    cfg = learner.config
    size = cfg["minibatch_size"]
    clip = float(cfg["clip_ratio"])
    actor_losses, critic_losses = [], []
    epoch_losses = [
        {"epoch": epoch, "actor_loss": None, "critic_loss": None}
        for epoch in range(1, cfg["epochs"] + 1)
    ]
    clipped_samples = 0
    actor_ratio_samples = 0
    kl_cutoff = False
    approx_kl = 0.0
    for epoch in epoch_losses:
        first_loss = len(actor_losses)
        for indices in _batches(successes, size, shuffle=True):
            items = [transitions[index] for index in indices]
            batch = learner.actor.prepare([item.observation for item in items])
            logprob = learner.logprob(batch, items)
            log_ratio = logprob - logprob.new_tensor(
                [item.old_logprob for item in items]
            )
            ratio = log_ratio.exp()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean().item()
            if not math.isfinite(approx_kl) or approx_kl > float(cfg["target_kl"]):
                kl_cutoff = True
                break
            advantage = advantages[indices]
            loss = -torch.minimum(
                ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage
            ).mean()
            learner.actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                learner.actor_parameters, 0.5, error_if_nonfinite=True
            )
            learner.actor_optimizer.step()
            actor_losses.append(loss.item())
            ratio = ratio.detach()
            clipped_samples += ((ratio < 1 - clip) | (ratio > 1 + clip)).sum().item()
            actor_ratio_samples += ratio.numel()
        epoch["actor_loss"] = _mean(actor_losses[first_loss:])
        if kl_cutoff:
            break
    for epoch in epoch_losses:
        first_loss = len(critic_losses)
        for indices in _batches(range(len(transitions)), size, shuffle=True):
            batch = learner.actor.prepare(
                [transitions[index].observation for index in indices]
            )
            loss = F.mse_loss(learner.critic(batch), targets[indices])
            learner.critic_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                learner.critic.parameters(), 0.5, error_if_nonfinite=True
            )
            learner.critic_optimizer.step()
            critic_losses.append(loss.item())
        epoch["critic_loss"] = _mean(critic_losses[first_loss:])
    return {
        "episodes": len(episodes),
        "success_episodes": success_episodes,
        "success_rate": success_episodes / len(episodes),
        "mean_episode_return": _mean(episode_returns),
        "actor_samples": len(successes),
        "critic_samples": len(transitions),
        "actor_steps": len(actor_losses),
        "actor_loss": _mean(actor_losses),
        "critic_loss": _mean(critic_losses),
        "epoch_losses": epoch_losses,
        "entropy": learner.actor.action_entropy(),
        "clip_fraction": (
            clipped_samples / actor_ratio_samples if actor_ratio_samples else None
        ),
        "approx_kl": approx_kl if math.isfinite(approx_kl) else None,
        "kl_cutoff": kl_cutoff,
    }
