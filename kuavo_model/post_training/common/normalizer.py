"""Use frozen native processor pipelines without assuming a numbered stats file."""

from __future__ import annotations

import torch


class NativeProcessors:
    def __init__(self, policy_config, checkpoint, device, pipelines=None):
        self.device = torch.device(device)
        self.config = policy_config
        self.checkpoint = checkpoint
        if pipelines is None:
            from lerobot.policies.factory import make_pre_post_processors

            pipelines = make_pre_post_processors(
                policy_cfg=policy_config,
                pretrained_path=str(checkpoint),
                dataset_stats=None,
                preprocessor_overrides={"device_processor": {"device": str(self.device)}},
            )
        self.preprocessor, self.postprocessor = pipelines

    def fork(self):
        """Independent per-environment processor state, with the same frozen stats."""
        return type(self)(self.config, self.checkpoint, self.device)

    def prepare_history(self, observation):
        state = observation["observation.state"]
        if state.ndim != 3:
            raise ValueError("Policy observations must be [batch, history, ...]")
        batch_size, history = state.shape[:2]
        flat = {}
        for key in self.config.input_features:
            value = observation[key]
            if value.shape[:2] != (batch_size, history):
                raise ValueError(f"Inconsistent history/batch dimensions: {key}")
            value = value.reshape(batch_size * history, *value.shape[2:])
            if value.dtype == torch.uint8:
                value = value.float() / 255.0
            else:
                value = value.float()
            flat[key] = value.to(self.device)
        processed = self.preprocessor(flat)
        return {key: processed[key].to(self.device).reshape(
            batch_size, history, *processed[key].shape[1:]) for key in self.config.input_features}

    def to_environment(self, actions):
        if actions.ndim != 3:
            raise ValueError("Actions must have shape [batch, steps, action_dim]")
        batch, steps, dimension = actions.shape
        processed = self.postprocessor(actions.reshape(batch * steps, dimension))
        if not isinstance(processed, torch.Tensor) or processed.numel() != actions.numel():
            raise TypeError("Native action postprocessor must return an equally shaped tensor")
        return processed.reshape(batch, steps, dimension)

    def reset(self):
        for processor in (self.preprocessor, self.postprocessor):
            reset = getattr(processor, "reset", None)
            if reset is not None:
                reset()
