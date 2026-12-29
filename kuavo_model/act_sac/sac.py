"""One-control-step Bellman updates with native differentiable ACT candidates."""

import math
from copy import deepcopy

import numpy as np
import torch
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE
from torch import nn
from torch.nn import functional as F

from kuavo_data.posttrain.dataset import (
    ARMS,
    GRIP,
    EpisodeProgress,
    bundle_fingerprints,
)
from kuavo_deploy.utils.policy_loader_posttrain import load_native_policy_bundle


class Native:
    def __init__(self, path, device, replay):
        self.policy, self.preprocess, self.postprocess, _ = load_native_policy_bundle(
            path,
            device,
            strict=True,
        )
        self.device = device
        self.replay = replay
        self.images = tuple(self.policy.config.image_features)

    def inputs(self, paths):
        return self.prepare([self.replay.observation(p) for p in paths])

    def prepare(self, rows):
        batch = {
            key: torch.from_numpy(np.stack([o[key] for o in rows])).to(self.device)
            for key in self.replay.shapes
        }
        batch["task"] = [self.replay.prompt] * len(rows)
        obs = self.preprocess(batch)
        return {key: obs[key].to(self.device) for key in self.replay.shapes}

    def plan(self, inputs):
        return self.policy.model({**inputs, OBS_IMAGES: [inputs[key] for key in self.images]})[0]

    def physical(self, normalized):
        shape = normalized.shape
        return self.postprocess(normalized.reshape(-1, shape[-1])).to(self.device).reshape(shape)

    def mean(self, rows):
        plan = self.plan(self.inputs([r.origin for r in rows]))
        row = torch.arange(len(rows), device=self.device)
        offset = torch.tensor([r.offset for r in rows], device=self.device)
        candidate = plan[row, offset]
        if self.replay.coeff is not None and self.replay.chunk > 1:
            # Match ACTTemporalEnsembler without backpropagating into the recorded history.
            counts = torch.tensor(
                [int(r.counts[0, 0]) if r.counts is not None else 0 for r in rows], device=self.device
            )
            previous = torch.as_tensor(
                np.stack(
                    [r.history[0] if r.history is not None else np.zeros(16, dtype=np.float32) for r in rows]
                ),
                device=self.device,
            )
            weights = torch.exp(-self.replay.coeff * torch.arange(self.replay.chunk, device=self.device))
            total = weights.cumsum(0)
            prior = F.pad(total, (1, 0))[counts]
            candidate = (previous * prior[:, None] + candidate * weights[counts, None]) / total[counts, None]
        return self.physical(candidate)


class TwinQ(nn.Module):
    def __init__(self, native, hidden):
        super().__init__()
        self.images = native.images
        self.backbone = deepcopy(native.policy.model.backbone).requires_grad_(True)
        visual_dim = native.policy.model.encoder_img_feat_input_proj.in_channels
        # Current action is a separate input. Context contains only plan steps after it.
        width = visual_dim * len(self.images) + 16 + 16 + native.replay.context_size
        sizes = [width, *hidden]
        self.heads = nn.ModuleList(
            nn.Sequential(
                *[layer for a, b in zip(sizes, sizes[1:]) for layer in (nn.Linear(a, b), nn.ReLU())],
                nn.Linear(sizes[-1], 1),
            )
            for _ in range(2)
        )

    def forward(self, obs, action, context):
        visual = [self.backbone(obs[k])["feature_map"].mean(dim=(-2, -1)) for k in self.images]
        features = torch.cat([*visual, obs[OBS_STATE], action, context], dim=1)
        return torch.cat([head(features) for head in self.heads], dim=1)


class CriticInputs:
    def __init__(self, actor):
        self.device = actor.device
        self.horizon = actor.replay.horizon
        self.replay = actor.replay
        self.low, self.high = (self.tensor(x) for x in actor.replay.limits)
        self.action_half_width = (self.high - self.low) / 2

    def tensor(self, values):
        return torch.as_tensor(np.asarray(values), dtype=torch.float32, device=self.device)

    def normalized_action(self, action):
        return (action - self.low) / self.action_half_width - 1

    def context(self, rows):
        if self.replay.coeff is not None:
            state = np.zeros((len(rows), self.replay.chunk - 1, 17), dtype=np.float32)
            for i, r in enumerate(rows):
                if r.history is not None:
                    state[i, :, :16] = r.history
                    state[i, :, 16:] = r.counts / self.replay.chunk
            return self.tensor(state).flatten(1)
        queue = np.zeros((len(rows), self.horizon, 16), dtype=np.float32)
        for i, row in enumerate(rows):
            start = row.offset + 1
            queue[i, start:] = row.plan[start : self.horizon]
        offsets = self.tensor([row.offset / self.horizon for row in rows])[:, None]
        return torch.cat([offsets, self.tensor(queue).flatten(1)], dim=1)


class Update(CriticInputs):
    def __init__(self, actor, cfg):
        super().__init__(actor)
        self.actor, self.cfg = actor, cfg
        self.critic = TwinQ(actor, cfg["critic_hidden_dims"]).to(self.device).eval()
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg["critic_lr"])

    def coordinate_limits(self, key_arm, key_grip):
        result = torch.full((16,), self.cfg[key_arm], device=self.device)
        result[GRIP] = self.cfg[key_grip]
        return result

    def gradient_step(self, optimizer, loss, params):
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(params, self.cfg["grad_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return float(norm)

    def critic_step(self, pairs, *, policy_target, mc_returns=None):
        rows = [r for r, _ in pairs]
        terminal_count = sum(row.done for row in rows)
        bootstrap_count = 0
        with torch.no_grad():
            if mc_returns is not None:
                # Full observed return. The target critic and the next action
                # are not used in this branch.
                targets = self.tensor([mc_returns[row.current] for row in rows])
            else:
                targets = self.tensor([r.reward for r in rows])
                indices = [i for i, row in enumerate(rows) if not row.done]
                following = [pairs[i][1] for i in indices]
                bootstrap_count = len(indices)
                if any(row is None for row in following):
                    raise ValueError("A nonterminal row is missing its next recorded action")
            if bootstrap_count:
                obs_next = self.actor.inputs([row.current for row in following])
                if policy_target:
                    mean = self.actor.mean(following)
                    std = self.log_std.exp()
                    action = self.explore(mean, std)
                    entropy = self.relative_density(mean, std, self.reference_std)
                    entropy_cost = self.log_alpha.exp() * entropy
                else:
                    action = self.tensor([row.action for row in following])
                    entropy_cost = 0.0
                action_next = self.normalized_action(action)
                values = (
                    self.target(obs_next, action_next, self.context(following)).amin(dim=1) - entropy_cost
                )
                targets[indices] += self.cfg["gamma"] * values
            obs = self.actor.inputs([row.current for row in rows])
        actions = self.normalized_action(self.tensor([r.action for r in rows]))
        q = self.critic(obs, actions, self.context(rows))
        loss = F.mse_loss(q, targets[:, None].expand_as(q))
        gradient = self.gradient_step(self.critic_opt, loss, self.critic.parameters())
        with torch.no_grad():
            for target, online in zip(self.target.parameters(), self.critic.parameters(), strict=True):
                target.lerp_(online, self.cfg["tau"])
        return {
            "critic_loss": float(loss.detach()),
            "critic_grad_norm": gradient,
            "bootstrap_rows": bootstrap_count,
            "terminal_rows": terminal_count,
        }

    def explore(self, mean, std):
        delta = (torch.randn_like(mean) * std).clamp(-self.cap, self.cap)
        bounded = (mean + delta).clamp(self.low, self.high)
        return torch.where((mean >= self.low) & (mean <= self.high), bounded, mean.clamp(self.low, self.high))

    def relative_density(self, mean, std, reference_std):
        # Expected log density in normalized coordinates under the real capped
        # sampler, including probability mass at each reachable limit.
        lower = (self.low - mean).maximum(-self.cap)
        upper = (self.high - mean).minimum(self.cap)
        inside = (lower < upper) & (mean >= self.low) & (mean <= self.high)

        def expected(scale):
            left = (lower / scale).clamp(-12, 12)
            right = (upper / scale).clamp(-12, 12)
            log_left, log_right = torch.special.log_ndtr(left), torch.special.log_ndtr(-right)
            p_left, p_right = log_left.exp(), log_right.exp()
            interior = (1 - p_left - p_right).clamp(0, 1)
            constant = 0.5 * math.log(2 * math.pi)
            moment = (
                interior
                + left * (-0.5 * left.square() - constant).exp()
                - right * (-0.5 * right.square() - constant).exp()
            )
            return (
                p_left * log_left
                + p_right * log_right
                - interior * ((scale / self.action_half_width).log() + constant)
                - 0.5 * moment
            )

        return torch.where(inside, expected(std) - expected(reference_std), 0.0).mean(dim=1)

    def start_actor(self):
        # Deployment uses z=0. The training-only VAE stays fixed.
        self.params = [
            p
            for name, p in self.actor.policy.named_parameters()
            if p.requires_grad and not name.startswith("model.vae_encoder")
        ]
        self.reference_std = self.coordinate_limits("arm_std_rad", "gripper_std")
        self.cap = self.coordinate_limits("arm_noise_cap_rad", "gripper_noise_cap")
        self.log_std = nn.Parameter(self.reference_std.log())
        self.log_alpha = nn.Parameter(self.tensor(math.log(self.cfg["temperature_init"])))
        self.actor_opt = torch.optim.Adam([*self.params, self.log_std], lr=self.cfg["actor_lr"])
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.cfg["temperature_lr"])
        self.scales = self.tensor(
            [math.radians(self.cfg["arm_reference_deg"]), self.cfg["gripper_reference"]]
        )
        self.std_min = self.tensor(
            [self.cfg["gripper_std_range" if j in GRIP else "arm_std_range_rad"][0] for j in range(16)]
        ).log()
        self.std_max = self.tensor(
            [self.cfg["gripper_std_range" if j in GRIP else "arm_std_range_rad"][1] for j in range(16)]
        ).log()

    def actor_step(self, pairs):
        rows = [r for r, _ in pairs]
        params = [*self.params, self.log_std]
        with torch.no_grad():
            obs = self.actor.inputs([row.current for row in rows])
        self.critic.requires_grad_(False)
        try:
            mean = self.actor.mean(rows)
            std = self.log_std.exp()
            rel_density = self.relative_density(mean, std, self.reference_std)
            q = self.critic(obs, self.normalized_action(self.explore(mean, std)), self.context(rows)).amin(
                dim=1
            )
            sac_loss = (self.log_alpha.detach().exp() * rel_density - q).mean()
            reference = torch.stack([self.base_plans[row.origin][row.offset] for row in rows]).to(self.device)
            delta = mean - reference
            arms = (delta[:, ARMS] / self.scales[0]).square().mean()
            grips = (delta[:, GRIP] / self.scales[1]).square().mean()
            act_loss = 0.5 * (arms + grips)
            loss = sac_loss + self.cfg["act_loss_weight"] * act_loss
            grad = self.gradient_step(self.actor_opt, loss, params)
        finally:
            self.critic.requires_grad_(True)
        with torch.no_grad():
            self.log_std.clamp_(self.std_min, self.std_max)
        temperature = -(self.log_alpha * (rel_density.detach() + self.cfg["target_entropy"])).mean()
        self.gradient_step(self.alpha_opt, temperature, [self.log_alpha])
        temperature_loss = float(temperature.detach())
        return {
            "actor_loss": float(loss.detach()),
            "sac_loss": float(sac_loss.detach()),
            "act_loss": float(act_loss.detach()),
            "actor_grad_norm": grad,
            "temperature_loss": temperature_loss,
            "temperature": float(self.log_alpha.detach().exp()),
        }


@torch.no_grad()
def collect_base_plans(actor, episodes):
    replay = actor.replay
    worst = 0.0
    checked = 0
    plans = {}
    progress = EpisodeProgress("Replaying Base ACT", len(episodes))
    for ep in episodes:
        same_policy = ep.identity["behavior_sha256"] == replay.fingerprints["model.safetensors"]
        checked += int(same_policy)
        for i in range(0, len(ep.steps), replay.horizon):
            rows = ep.steps[i : i + replay.horizon]
            # Hold the behavior history fixed when comparing two candidate plans.
            plan = (
                actor.mean(rows)
                if replay.coeff is not None
                else actor.physical(actor.plan(actor.inputs([rows[0].origin])))[0, : replay.horizon]
            )
            plans[rows[0].origin] = plan.cpu()
            predicted = plan[: len(rows)]
            if not torch.isfinite(predicted).all():
                raise ValueError(f"{ep.folder}: non-finite recreated Base plan")
            if same_policy:
                logged = torch.as_tensor(np.stack([row.mean for row in rows]), device=actor.device)
                worst = max(worst, float((predicted - logged).abs().max()))
        progress.advance(len(ep.steps))
    if not math.isfinite(worst) or worst > 0.001:
        raise ValueError(f"Native ACT replay mean differs from the recorded mean: max_abs={worst:.7g}")
    return plans, worst, checked


@torch.no_grad()
def verify_export(actor, path, replay):
    checked = Native(path, actor.device, replay)
    if (
        checked.policy.config.n_action_steps != replay.horizon
        or checked.policy.config.chunk_size != replay.chunk
        or checked.policy.config.temporal_ensemble_coeff != replay.coeff
    ):
        raise ValueError("The export changed native ACT queue settings")
    checked_files = bundle_fingerprints(path)
    for name, digest in replay.fingerprints.items():
        if name.startswith("policy_") and checked_files.get(name) != digest:
            raise ValueError(f"Export processor differs from the recording: {name}")
    max_error = 0.0
    commands = 0
    for episode in replay.episodes[:2]:
        actor.policy.reset()
        checked.policy.reset()
        for row in episode.steps[:2]:
            expected = actor.physical(actor.policy.select_action(actor.inputs([row.current])))[0]
            observed = checked.inputs([row.current])
            picked = checked.physical(checked.policy.select_action(observed))[0]
            torch.testing.assert_close(picked, expected, atol=1e-5, rtol=1e-5)
            max_error = max(max_error, float((picked - expected).abs().max()))
            commands += 1
    return {
        "native_strict_reload": True,
        "queue_actions_replayed": commands,
        "queue_max_abs_reload_error": max_error,
        "model_sha256": checked_files["model.safetensors"],
    }
