"""Task-specific joint command and tracking safety checks."""

from dataclasses import dataclass
from typing import Any

import numpy as np

ARM_JOINT_NAMES = [f"{side}_J{i}" for side in ("left", "right") for i in range(1, 8)]


@dataclass(frozen=True)
class SafetyResult:
    safe: bool
    reason: str
    details: dict[str, Any]


class SafetySupervisor:
    def __init__(self, *, joint_delta_limits, startup_max_deviation, tracking_error_limits):
        for key, values in (
            ("joint_delta_limits", joint_delta_limits),
            ("tracking_error_limits", tracking_error_limits),
        ):
            if not isinstance(values, (list, tuple)) or any(type(v) not in (int, float) for v in values):
                raise ValueError(f"Set {key} to 14 positive numbers in radians")
        self.task_name = "posttrain"
        self.delta_q_limit = self._arm14(joint_delta_limits, "joint_delta_limits")
        self.tracking_limits = self._arm14(tracking_error_limits, "tracking_error_limits")
        if type(startup_max_deviation) not in (int, float) or not np.isfinite(startup_max_deviation):
            raise ValueError("Set startup_max_deviation in radians")
        self.startup_max_deviation = float(startup_max_deviation)
        if min(self.delta_q_limit.min(), self.tracking_limits.min(), self.startup_max_deviation) <= 0:
            raise ValueError("All safety limits must be strictly positive")

    @staticmethod
    def parse_action(action: Any) -> np.ndarray:
        values = np.asarray(action, dtype=np.float64)

        if values.shape != (16,) or not np.isfinite(values).all():
            raise ValueError(f"Expected finite action (16,), got {values.shape}")

        return np.concatenate((values[:7], values[8:15]))

    @staticmethod
    def _arm14(q: Any, name: str) -> np.ndarray:
        values = np.asarray(q, dtype=np.float64)

        if values.shape != (14,) or not np.isfinite(values).all():
            raise ValueError(f"{name} must have finite shape (14,)")

        return values

    def _compare(
        self,
        q_cmd: Any,
        q_ref: Any,
        reason: str,
        limits: np.ndarray | None = None,
    ) -> SafetyResult:

        try:
            q_cmd = self._arm14(q_cmd, "q_cmd")
            q_ref = self._arm14(q_ref, "q_ref")
        except (TypeError, ValueError) as exc:
            return SafetyResult(
                False,
                "invalid_safety_input",
                {"error": str(exc)},
            )

        delta = np.abs(q_cmd - q_ref)

        limits = self.delta_q_limit if limits is None else limits
        indices = np.flatnonzero(delta > limits).tolist()

        details = {
            "safety_task": self.task_name,
            "violating_joint_indices": indices,
            "violating_joint_names": [ARM_JOINT_NAMES[i] for i in indices],
            "q_ref": q_ref.copy(),
            "q_cmd": q_cmd.copy(),
            "delta_q": delta,
            "delta_q_limit": limits.copy(),
        }

        return SafetyResult(
            safe=not indices,
            reason=reason if indices else "ok",
            details=details,
        )

    def check_startup_target(self, q_target: Any, actual: Any) -> SafetyResult:
        """Check the whole startup move; this does not authorize a direct jump."""
        limits = (
            np.full(14, self.startup_max_deviation)
            if self.startup_max_deviation is not None
            else self.delta_q_limit
        )
        return self._compare(q_target, actual, "initial_target_deviation_limit_exceeded", limits=limits)

    def plan_startup(self, q_target: Any, actual: Any) -> np.ndarray:
        """Plan a bounded joint-space ramp, checked again against live feedback."""
        result = self.check_startup_target(q_target, actual)
        if not result.safe:
            raise ValueError(f"Startup rejected: {result.reason}; {result.details}")
        target = self._arm14(q_target, "q_target")
        start = self._arm14(actual, "actual")
        ratio = float(np.max(np.abs(target - start) / self.delta_q_limit))
        # Leave half the command limit as margin while traversing a larger gap.
        steps = 1 if ratio <= 1.0 else int(np.ceil(2.0 * ratio))
        return np.linspace(start, target, steps + 1)[1:]

    def check_command_continuity(
        self,
        action: Any,
        previous_command: Any,
    ) -> SafetyResult:

        try:
            q_cmd = self.parse_action(action)
        except (TypeError, ValueError) as exc:
            return SafetyResult(
                False,
                "invalid_safety_input",
                {"error": str(exc)},
            )

        return self._compare(
            q_cmd,
            previous_command,
            "command_continuity_limit_exceeded",
        )

    def check_tracking(
        self,
        last_command: Any,
        actual: Any,
    ) -> SafetyResult:

        return self._compare(
            last_command,
            actual,
            "tracking_error_limit_exceeded",
            self.tracking_limits,
        )

    def check(
        self,
        action: Any,
        q_ref: Any,
    ) -> SafetyResult:

        # Retained for first-step validation.
        try:
            q_cmd = self.parse_action(action)
        except (TypeError, ValueError) as exc:
            return SafetyResult(
                False,
                "invalid_safety_input",
                {"error": str(exc)},
            )

        return self._compare(
            q_cmd,
            q_ref,
            "initial_target_deviation_limit_exceeded",
        )
