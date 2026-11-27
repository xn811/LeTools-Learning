"""Separate predicted horizon, executed prefix and physical control time."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ActionChunkSpec:
    policy_type: str
    state_dim: int
    action_dim: int
    image_keys: tuple[str, ...]
    n_obs_steps: int
    horizon: int
    n_action_steps: int
    action_start: int
    control_hz: int

    def __post_init__(self):
        if min(self.state_dim, self.action_dim, self.n_obs_steps, self.horizon,
               self.n_action_steps, self.control_hz) < 1:
            raise ValueError("All dimensions and control_hz must be positive")
        if self.action_start < 0 or self.action_start + self.n_action_steps > self.horizon:
            raise ValueError("Executed action slice exceeds the prediction horizon")

    @property
    def action_slice(self) -> slice:
        return slice(self.action_start, self.action_start + self.n_action_steps)

    def discount(self, gamma: float, steps_executed: int) -> float:
        if not 1 <= steps_executed <= self.n_action_steps:
            raise ValueError("steps_executed must describe a nonempty executed prefix")
        return gamma ** steps_executed
