"""Frozen Diffusion Policy with a trainable residual and a deployment interface."""

import torch
from torch import nn

from ..common.distributions import ActorDraw
from ..common.interfaces import PolicyCapabilities
from ..common.transitions import PolicySample
from .actor import ResidualActor
from .composition import ActionComposer


class ResidualAdapter(nn.Module):
    capabilities = PolicyCapabilities(
        action_chunk_log_prob=False,
        denoising_step_log_prob=False,
        reparameterized_sampling=True,
        deterministic_deployment=False,
        native_checkpoint_export=False,
        trainable_entropy=True,
        composite_checkpoint_export=True,
    )
    bundle_kind = "residual"
    entropy_kind = "unit_residual_conditional"

    def __init__(self, base, cfg):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.settings, self.device = cfg, base.device
        self.spec, self.feature_shapes = base.spec, base.feature_shapes
        self.checkpoint, self.source_config = base.checkpoint, base.source_config
        self.encoder, dimension = base.make_value_encoder()
        self.encoder.requires_grad_(False).eval().to(self.device)
        self.actor = ResidualActor(
            dimension, self.spec.n_action_steps, self.spec.action_dim, cfg["residual"]
        ).to(self.device)
        self.composer = ActionComposer(self.spec.action_dim, cfg["residual"], self.device)
        self.critic_action_shape = (self.spec.n_action_steps, self.spec.action_dim)

    @property
    def processors(self):
        return self.base.processors

    @processors.setter
    def processors(self, value):
        self.base.processors = value

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        self.encoder.eval()
        return self

    @torch.no_grad()
    def prepare_context(self, observation):
        sample = self.base.sample_for_rollout(observation, deterministic=True)
        chunk = sample.model_actions[:, self.spec.action_slice]
        if tuple(chunk.shape[1:]) != self.critic_action_shape:
            raise ValueError("Frozen policy returned an unexpected execution chunk")
        features = self.encoder(self.base.prepare_observation(observation))
        return {"base_chunk": chunk.detach(), "features": features.detach()}

    def _distribution(self, context):
        return self.actor(
            context["features"].to(self.device), context["base_chunk"].to(self.device)
        )

    @torch.no_grad()
    def sample_for_rollout(self, observation, deterministic=False, policy_version=0, context=None):
        context = self.prepare_context(observation) if context is None else context
        residual, log_prob, latent = self._distribution(context).sample(deterministic)
        command = self.composer(context["base_chunk"].to(self.device), residual)
        return PolicySample(
            self.processors.to_environment(command),
            command,
            log_prob[:, None],
            torch.ones((command.shape[0], 1), dtype=torch.bool, device=self.device),
            {**context, "residual": residual, "pre_tanh": latent},
            policy_version,
        )

    def sample_for_update(self, observation, context):
        if not context:
            raise ValueError("Residual updates require the collected frozen-base context")
        residual, log_prob, _ = self._distribution(context).sample()
        command = self.composer(context["base_chunk"].to(self.device), residual)
        return ActorDraw(command, -log_prob, self.entropy_kind)

    def get_parameter_groups(self, actor_lr):
        return [{"params": list(self.actor.parameters()), "lr": actor_lr}]

    def make_value_encoder(self):
        return self.base.make_value_encoder()

    def learning_state_dict(self):
        return self.actor.state_dict()

    def load_learning_state_dict(self, state):
        self.actor.load_state_dict(state, strict=True)

    def reset_episode(self):
        self.base.reset_episode()

    def after_actor_update(self):
        self.base.eval()
        self.encoder.eval()
