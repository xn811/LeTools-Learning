"""Per-episode AR(1) noise in physical action units."""

import numpy as np

from kuavo_data.posttrain.recording import GRIPPERS, vector


def exploration_for(config, seed):
    spec = dict(config["exploration"])
    if config["zero_noise"]:
        for name in ("arm_std_rad", "arm_max_abs_rad", "gripper_std", "gripper_max_abs"):
            spec[name] = 0.0
    return Exploration(spec, seed)


class Exploration:
    def __init__(self, spec, seed):
        if not isinstance(spec, dict):
            raise ValueError("post_train.exploration 必须是包含噪声参数的映射")

        def number(key):
            value = spec.get(key)
            try:
                if isinstance(value, bool):
                    raise ValueError
                return float(value)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"post_train.exploration.{key} 必须是数值，收到 {value!r}") from None

        self.rho = number("ar1_rho")
        if not 0 <= self.rho < 1:
            raise ValueError(f"需要 0 <= ar1_rho < 1，当前 ar1_rho={self.rho}")
        self.innovation_scale = np.sqrt(1 - self.rho**2)
        self.previous_raw = None
        self.parameters = {"ar1_rho": self.rho}
        for std_key, cap_key, ceiling in (
            ("arm_std_rad", "arm_max_abs_rad", 0.05),
            ("gripper_std", "gripper_max_abs", 0.01),
        ):
            std, cap = number(std_key), number(cap_key)
            if not 0 <= std <= cap <= ceiling:
                raise ValueError(
                    f"需要 0 <= {std_key} <= {cap_key} <= {ceiling}，当前 {std_key}={std}，{cap_key}={cap}"
                )
            if (std > 0) != (cap > 0):
                raise ValueError(f"{std_key} and {cap_key} must both be zero or both be positive")
            self.parameters[std_key] = std
            self.parameters[cap_key] = cap
        self.std = np.full(16, self.parameters["arm_std_rad"])
        self.std[GRIPPERS] = self.parameters["gripper_std"]
        self.limit = np.full(16, self.parameters["arm_max_abs_rad"])
        self.limit[GRIPPERS] = self.parameters["gripper_max_abs"]
        self.rng = np.random.default_rng(seed)

    def request(self, mean, low, high, *, record=None):
        mean = vector(mean, 16)
        if self.std.any():
            # Start each rollout at stationarity. Only the output is clipped.
            raw = self.rng.normal(scale=self.std)
            if self.previous_raw is not None:
                raw = self.rho * self.previous_raw + self.innovation_scale * raw
            self.previous_raw = raw.copy()
            noise = raw.clip(-self.limit, self.limit)
            # Preserve any native out-of-box target for the original pre-clip guard.
            bounded = np.clip(mean + noise, low, high)
            request = np.where((mean >= low) & (mean <= high), bounded, mean)
        else:
            raw = noise = np.zeros_like(mean)
            request = mean.copy()
        if record is not None:
            record.update(action_noise_raw=raw, action_noise_effective=request - mean)
        return request, noise
