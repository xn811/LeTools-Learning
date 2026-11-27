"""Raw histories are stored on CPU; RGB is uint8 until native preprocessing."""

from __future__ import annotations

from collections import deque

import torch

from .action_chunk import ActionChunkSpec


class ObservationHistory:
    def __init__(self, spec: ActionChunkSpec, feature_shapes: dict[str, tuple]):
        self.spec = spec
        self.shapes = feature_shapes
        self.frames = deque(maxlen=spec.n_obs_steps)

    def _frame(self, observation) -> dict[str, torch.Tensor]:
        frame = {}
        for key, shape in self.shapes.items():
            if key not in observation:
                raise KeyError(f"Missing checkpoint observation: {key}")
            value = torch.as_tensor(observation[key]).detach().cpu()
            if tuple(value.shape) == (1, *shape):
                value = value[0]
            if tuple(value.shape) != shape:
                raise ValueError(f"{key}: expected {shape}, got {tuple(value.shape)}")
            if not torch.isfinite(value).all():
                raise FloatingPointError(f"Nonfinite observation: {key}")
            if key in self.spec.image_keys:
                if value.dtype != torch.uint8:
                    if value.min() < 0 or value.max() > 1.001:
                        raise ValueError(f"{key}: floating RGB observations must be in [0,1]")
                    value = (value * 255).round().clamp(0, 255).to(torch.uint8)
            else:
                value = value.float()
            frame[key] = value.clone()
        return frame

    def reset(self, observation):
        self.frames.clear()
        frame = self._frame(observation)
        # Native DiffusionPolicy repeats the first frame to initialize its queue.
        for _ in range(self.spec.n_obs_steps):
            self.frames.append(frame)
        return self.snapshot()

    def append(self, observation):
        self.frames.append(self._frame(observation))
        return self.snapshot()

    def snapshot(self):
        if len(self.frames) != self.spec.n_obs_steps:
            raise RuntimeError("Observation history has not been reset")
        return {k: torch.stack([f[k] for f in self.frames]).unsqueeze(0) for k in self.shapes}


def concatenate_observations(observations):
    keys = observations[0].keys()
    if any(o.keys() != keys for o in observations):
        raise ValueError("Rollout observations use inconsistent feature keys")
    return {k: torch.cat([o[k] for o in observations], dim=0) for k in keys}
