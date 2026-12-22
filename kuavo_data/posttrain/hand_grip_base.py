"""Isolated Base grip encoding. No imports of the original converter or ROS.

Both commands and measured positions use the same fixed P->G projection,
but remain separate arrays. Phase labels are derived ONLY from commands.
"""

from dataclasses import dataclass

import numpy as np

PHASE_NAMES_BASE = {-1: "unknown", 0: "initial_pose", 1: "pre_grasp", 2: "grasp"}


@dataclass(frozen=True)
class GripSettingsBase:
    initial_pose: tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    pre_grasp_pose: tuple = (0.0, 100.0, 0.0, 0.0, 0.0, 0.0)
    grasp_pose: tuple = (100.0, 100.0, 100.0, 100.0, 100.0, 100.0)
    initial_tolerance: float = 2.0
    enter_progress: float = 0.05
    exit_progress: float = 0.02
    min_duration_s: float = 0.0

    def __post_init__(self):
        for name in ("initial_pose", "pre_grasp_pose", "grasp_pose"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (6,) or not np.isfinite(value).all():
                raise ValueError(f"{name} must contain six finite RAW channel values")
            if ((value < 0) | (value > 100)).any():
                raise ValueError(f"{name} must use RAW 0..100 channel units")
            object.__setattr__(self, name, tuple(value.tolist()))
        if np.linalg.norm(np.subtract(self.grasp_pose, self.pre_grasp_pose)) < 1e-8:
            raise ValueError("Pre-grasp and Grasp endpoints must differ")
        if np.linalg.norm(np.subtract(self.pre_grasp_pose, self.initial_pose)) < 1e-8:
            raise ValueError("Initial and Pre-grasp endpoints must differ for phase labeling")
        values = [self.initial_tolerance, self.enter_progress, self.exit_progress, self.min_duration_s]
        if not np.isfinite(values).all() or self.initial_tolerance < 0 or self.min_duration_s < 0:
            raise ValueError("Phase tolerances/duration must be finite and nonnegative")
        if not 0 <= self.exit_progress < self.enter_progress <= 1:
            raise ValueError("Require 0 <= exit_progress < enter_progress <= 1")


def split_hands_base(values):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (12,) or not np.isfinite(values).all():
        raise ValueError("Expected 12 finite RAW hand channels, left6 then right6")
    return values.reshape(2, 6)


def selected_sides_base(which_arm):
    if which_arm not in ("left", "right", "both"):
        raise ValueError(f"Unknown which_arm: {which_arm}")
    return [0, 1] if which_arm == "both" else [0 if which_arm == "left" else 1]


def project_grip_base(values, settings):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] != 6 or not np.isfinite(values).all():
        raise ValueError("Expected finite RAW six-channel hand values")
    p = np.asarray(settings.pre_grasp_pose)
    direction = np.subtract(settings.grasp_pose, p)
    return np.clip(((values - p) @ direction) / (direction @ direction), 0.0, 1.0).astype(np.float32)
