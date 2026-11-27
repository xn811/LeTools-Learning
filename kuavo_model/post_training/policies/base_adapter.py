"""Public contract shared by the two native actor families."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

from ..checkpoints.loader import load_native_policy
from ..common.action_chunk import ActionChunkSpec
from ..common.normalizer import NativeProcessors


class PolicyAdapter(nn.Module, ABC):
    capabilities = None

    def __init__(self, cfg):
        super().__init__()
        self.settings = cfg
        self.device = torch.device(cfg["runtime"]["device"])
        options = cfg["policy"]
        self.native, self.checkpoint, self.source_config = load_native_policy(
            options["pretrained_path"], options["type"], self.device, options["n_action_steps"]
        )
        config = self.native.config
        self.feature_shapes = {k: tuple(v.shape) for k, v in config.input_features.items()}
        images = tuple(config.image_features)
        if set(self.feature_shapes) != {"observation.state", *images} or not images:
            raise ValueError("v1 requires RGB image features and observation.state only")
        if any(len(self.feature_shapes[k]) != 3 or self.feature_shapes[k][0] != 3 for k in images):
            raise ValueError("Only channel-first RGB checkpoint inputs are supported")
        self.spec = ActionChunkSpec(
            policy_type=options["type"],
            state_dim=int(config.robot_state_feature.shape[0]),
            action_dim=int(config.output_features["action"].shape[0]),
            image_keys=images,
            n_obs_steps=int(config.n_obs_steps),
            horizon=int(config.horizon if options["type"] == "diffusion" else config.chunk_size),
            n_action_steps=int(config.n_action_steps),
            action_start=int(config.n_obs_steps - 1 if options["type"] == "diffusion" else 0),
            control_hz=int(cfg["environment"]["control_hz"]),
        )
        self.processors = NativeProcessors(config, self.checkpoint, self.device)
        self.reference = None
        self.native.eval()

    def prepare_observation(self, observation):
        return self.processors.prepare_history(observation)

    def get_native_policy(self):
        return self.native

    def reset_episode(self):
        self.native.reset()
        self.processors.reset()

    def _parameter_groups(self, encoder_parameters, actor_lr, extra=()):
        encoder = list(encoder_parameters)
        encoder_ids = {id(p) for p in encoder}
        other = [p for p in self.native.parameters() if p.requires_grad and id(p) not in encoder_ids]
        groups = [{"params": other + list(extra), "lr": actor_lr}]
        trainable_encoder = [p for p in encoder if p.requires_grad]
        if trainable_encoder:
            groups.append({"params": trainable_encoder,
                           "lr": actor_lr * self.settings["policy"]["encoder_lr_scale"]})
        return [g for g in groups if g["params"]]

    @abstractmethod
    def get_parameter_groups(self, actor_lr): ...

    @abstractmethod
    def sample_for_rollout(self, observation, deterministic=False, policy_version=0): ...

    @abstractmethod
    def evaluate_log_prob(self, observation, sample, term_index): ...

    @abstractmethod
    def make_value_encoder(self): ...

    def after_actor_update(self):
        self.native.eval()
