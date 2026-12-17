"""Soft actor-critic for native ACT action chunks."""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import torch
import torch.nn.functional as F
from lerobot.utils.constants import OBS_STATE
from torch import nn
from torch.distributions import Normal

from .act import ACT_ENSEMBLE, NativeACT, ensemble_features
from .replay import ReplayBuffer


def _processor_digest(actor: NativeACT) -> str:
    digest = hashlib.sha256()
    for pipeline in (actor.preprocess, actor.postprocess):
        for step in pipeline.steps:
            config = step.get_config()
            config = {key: value for key, value in config.items() if key != "device"}
            state = step.state_dict()
            digest.update(
                json.dumps([type(step).__name__, config], sort_keys=True).encode()
            )
            for key, value in sorted(state.items()):
                digest.update(
                    json.dumps([key, list(value.shape), str(value.dtype)]).encode()
                )
                digest.update(
                    value.detach()
                    .cpu()
                    .contiguous()
                    .reshape(-1)
                    .view(torch.uint8)
                    .numpy()
                    .tobytes()
                )
    return digest.hexdigest()


class SACActor(NativeACT):
    state_file = "sac_state.pt"

    def __init__(
        self, checkpoint: Path, device: str, initial_std: float, action_bounds
    ):
        super().__init__(checkpoint, device)
        self.action_bounds = action_bounds
        low, high = action_bounds
        if low.shape != (self.action_dim,) or high.shape != (self.action_dim,):
            raise ValueError("Kuavo limits do not match the ACT action dimensions")
        device = self.native.config.device
        self.register_buffer(
            "action_low", torch.as_tensor(low, dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "action_high", torch.as_tensor(high, dtype=torch.float32, device=device)
        )
        self.log_std = nn.Parameter(
            torch.full((self.action_dim,), initial_std, device=device).log()
        )

    def rsample(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self._sample_mean(self.action_mean(batch))

    def _sample_mean(self, mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        physical_mean = self.postprocess(mean).to(mean)
        low = self.action_low.to(mean)
        width = self.action_high.to(mean) - low
        center = 2 * (physical_mean - low) / width - 1
        loc = center.clamp(-1 + 1e-4, 1 - 1e-4).atanh()
        dist = Normal(loc, self.log_std.clamp(-6.0, 0.0).exp())
        latent = dist.rsample()
        action = latent.tanh()
        log_jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
        log_prob = (dist.log_prob(latent) - log_jacobian).mean(dim=(-2, -1))
        return action, log_prob

    @torch.no_grad()
    def sample(self, observation: dict):
        batch = self.prepare([observation])
        action, _ = self._sample_mean(self.rollout_mean(batch))
        low, high = self.action_bounds
        plan = action[0].cpu()
        physical = low + (plan.double().numpy() + 1) * 0.5 * (high - low)
        return physical.clip(low, high), plan

    def replay_contract(self, settings, deploy) -> dict:
        contract = {
            "backend": settings.backend,
            "deploy": asdict(deploy.env),
            "events": {
                key: value
                for key, value in settings.backend_config.items()
                if key in {"episode_topic", "event_topic"}
            },
            "max_episode_steps": settings.env["max_episode_steps"],
            "max_episode_duration_s": settings.env.get("max_episode_duration_s"),
            "success_reward": settings.env["success_reward"],
            "failure_reward": settings.env["failure_reward"],
            "action_shape": [self.exec_steps, self.action_dim],
            "action_bounds": [limit.tolist() for limit in self.action_bounds],
            "observation_shapes": {
                key: list(feature.shape)
                for key, feature in self.native.config.input_features.items()
            },
            "processors": _processor_digest(self),
        }
        if self.ensemble_shape[0]:
            cfg = self.native.config
            contract["observation_shapes"][ACT_ENSEMBLE] = list(self.ensemble_shape)
            contract["temporal_ensemble"] = {"coefficient": cfg.temporal_ensemble_coeff}
        return contract


class TwinQ(nn.Module):
    def __init__(self, actor: SACActor, hidden_dims: list[int]):
        super().__init__()
        self.images = actor.images
        self.backbone = deepcopy(actor.native.model.backbone).requires_grad_(True)
        visual_size = actor.native.model.encoder_img_feat_input_proj.in_channels
        state_size = actor.native.config.robot_state_feature.shape[0]
        input_size = visual_size * len(self.images) + state_size
        self.history_steps, history_width = actor.ensemble_shape
        input_size += actor.exec_steps * actor.action_dim
        input_size += self.history_steps * history_width
        widths = [input_size, *hidden_dims]

        def head():
            layers = []
            for in_features, out_features in zip(widths, widths[1:]):
                layers.extend((nn.Linear(in_features, out_features), nn.ReLU()))
            return nn.Sequential(*layers, nn.Linear(widths[-1], 1))

        self.q1 = head()
        self.q2 = head()
        self.to(actor.log_std.device)

    def forward(self, batch: dict, actions: torch.Tensor) -> torch.Tensor:
        visual = [
            self.backbone(batch[name])["feature_map"].mean(dim=(-2, -1))
            for name in self.images
        ]
        features = [*visual, batch[OBS_STATE], actions.flatten(start_dim=1)]
        features.extend(ensemble_features(batch, self.history_steps))
        x = torch.cat(features, dim=-1)
        return torch.cat([self.q1(x), self.q2(x)], dim=-1)


class OnlineSAC:
    def __init__(self, actor: SACActor, config: dict, replay: ReplayBuffer):
        self.actor = actor.eval()
        self.config = config
        self.replay = replay
        self.device = actor.log_std.device
        self.critic = TwinQ(actor, config["critic_hidden_dims"]).eval()
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = nn.Parameter(
            torch.tensor(
                math.log(float(config["temperature_init"])), device=self.device
            )
        )
        self.actor_parameters = [p for p in actor.parameters() if p.requires_grad]
        self.actor_optimizer = torch.optim.Adam(
            self.actor_parameters, lr=float(config["actor_lr"])
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=float(config["critic_lr"])
        )
        self.temperature_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=float(config["temperature_lr"])
        )
        self.gradient_updates = 0

    @property
    def episodes_seen(self) -> int:
        return len(self.replay.seen)

    @torch.no_grad()
    def _target_values(self, samples) -> torch.Tensor:
        gamma = float(self.config["gamma"])
        values = torch.tensor(
            [
                sum(gamma**i * reward for i, reward in enumerate(item.rewards))
                for item in samples
            ],
            dtype=torch.float32,
            device=self.device,
        )
        bootstrap = [index for index, item in enumerate(samples) if not item.terminated]
        if bootstrap:
            batch = self.actor.prepare([samples[i].next_observation for i in bootstrap])
            action, log_prob = self.actor.rsample(batch)
            q_next = self.target(batch, action).amin(dim=-1)
            discounts = values.new_tensor(
                [gamma ** len(samples[i].rewards) for i in bootstrap]
            )
            values[bootstrap] += discounts * (q_next - self.log_alpha.exp() * log_prob)
        return values

    def _step(self, optimizer, loss, parameters) -> None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            parameters, float(self.config["grad_clip_norm"]), error_if_nonfinite=True
        )
        optimizer.step()

    def _actor_step(self, samples) -> dict:
        batch = self.actor.prepare([item.observation for item in samples])
        self.critic.requires_grad_(False)
        try:
            actions, log_prob = self.actor.rsample(batch)
            q = self.critic(batch, actions).amin(dim=-1)
            actor_loss = (self.log_alpha.detach().exp() * log_prob - q).mean()
            self._step(self.actor_optimizer, actor_loss, self.actor_parameters)
        finally:
            self.critic.requires_grad_(True)
        temperature_loss = -(
            self.log_alpha * (log_prob.detach() + float(self.config["target_entropy"]))
        ).mean()
        self._step(self.temperature_optimizer, temperature_loss, [self.log_alpha])
        return {
            "actor_loss": actor_loss.item(),
            "temperature_loss": temperature_loss.item(),
            "entropy": -log_prob.detach().mean().item(),
        }

    def _update_once(self) -> dict:
        size = self.config["minibatch_size"]
        samples = self.replay.sample(size)
        batch = self.actor.prepare([item.observation for item in samples])
        actions = torch.stack([item.actions for item in samples]).to(self.device)
        targets = self._target_values(samples)
        q = self.critic(batch, actions)
        critic_loss = F.mse_loss(q, targets[:, None].expand_as(q))
        self._step(self.critic_optimizer, critic_loss, self.critic.parameters())
        self.critic_optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for target, online in zip(
                self.target.parameters(), self.critic.parameters(), strict=True
            ):
                target.lerp_(online, float(self.config["tau"]))
        actor_samples = (
            self.replay.sample(size, success_only=True)
            if self.config["actor_state_sampling"] == "success_only"
            else samples
        )
        metrics = {"critic_loss": critic_loss.item()}
        if actor_samples:
            metrics.update(self._actor_step(actor_samples))
        self.gradient_updates += 1
        return metrics

    def update(self, episodes) -> dict:
        ids = [episode.episode_id for episode in episodes]
        if len(set(ids)) != len(ids) or set(ids).intersection(self.replay.seen):
            raise ValueError(
                "SAC batch contains a duplicate or previously ingested episode"
            )
        before = self.replay.seen_chunks
        for episode in episodes:
            self.replay.add(episode)
        new_chunks = self.replay.seen_chunks - before
        eligible = max(
            0, self.replay.seen_chunks - max(before, self.config["warmup_chunks"])
        )
        results = [
            self._update_once()
            for _ in range(eligible * self.config["updates_per_chunk"])
        ]

        metrics = {}
        for key in ("critic_loss", "actor_loss", "temperature_loss", "entropy"):
            values = [result[key] for result in results if key in result]
            metrics[key] = fmean(values) if values else None
        successes = sum(episode.outcome == "success" for episode in episodes)
        return {
            **metrics,
            "episodes": len(episodes),
            "success_episodes": successes,
            "success_rate": successes / len(episodes),
            "mean_episode_return": fmean(
                sum(sum(item.rewards) for item in episode.transitions)
                for episode in episodes
            ),
            "temperature": self.log_alpha.detach().exp().item(),
            "new_chunks": new_chunks,
            "replay_chunks": self.replay.size,
            "critic_steps": len(results),
            "actor_steps": sum("actor_loss" in result for result in results),
            "gradient_updates": self.gradient_updates,
        }

    def _training_config(self) -> dict:
        schedule = {
            "updates",
            "checkpoint_every_updates",
            "eval_episodes",
            "min_steps_per_update",
        }
        return {key: value for key, value in self.config.items() if key not in schedule}

    def checkpoint_state(self, directory: Path) -> dict:
        return {
            "schema_version": 1,
            "training_config": self._training_config(),
            "log_std": self.actor.log_std.detach().cpu(),
            "critic": self.critic.state_dict(),
            "target": self.target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "temperature_optimizer": self.temperature_optimizer.state_dict(),
            "gradient_updates": self.gradient_updates,
            "replay": self.replay.save_checkpoint(directory / "replay"),
        }

    def restore_checkpoint(self, state: dict, directory: Path) -> None:
        if (
            state["schema_version"] != 1
            or state["training_config"] != self._training_config()
        ):
            raise ValueError(
                "SAC resume requires the original SAC training configuration"
            )
        self.critic.load_state_dict(state["critic"])
        self.target.load_state_dict(state["target"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.temperature_optimizer.load_state_dict(state["temperature_optimizer"])
        self.gradient_updates = state["gradient_updates"]
        self.replay.restore_checkpoint(directory / "replay", state["replay"])
