"""Explicit simulator faults; ordinary task failures are valid rollout data."""

RECOVERABLE_CODES = frozenset({"stale_observations", "generation_changed", "sdk_control_unavailable",
                               "reset_service_unavailable", "reset_init_timeout"})


class SimulationFault(RuntimeError):
    def __init__(self, message, code, *, env_id=None, operation=None):
        if code not in RECOVERABLE_CODES:
            raise ValueError("Unknown simulator recovery code")
        super().__init__(message)
        self.code, self.env_id, self.operation = code, env_id, operation

    def details(self):
        return {"code": self.code, "env_id": self.env_id, "operation": self.operation}


def sdk_initialization_fault(error):
    """Adapt the SDK's exact connection report, only at native environment init.

    The SDK exposes these failures as plain RuntimeError rather than a typed
    connection exception. Reject every unknown or mixed report; the full error
    is retained as the cause by the caller. This does not retry arbitrary SDK
    errors, missing dependencies or deployment validation failures.
    """
    if type(error) is not RuntimeError:
        return None
    prefix = "[Core] initialize failed:"
    message = str(error)
    if not message.startswith(prefix):
        return None
    body, separator, _hint = message[len(prefix):].partition(", please check the robot is launched,")
    if not separator:
        return None
    failures = [part.strip().rstrip(".") for part in body.split(",") if part.strip()]
    known = {f"Failed to connect to {part} control topics" for part in ("arm", "head", "motion", "end effector")}
    if not failures or any(failure not in known for failure in failures):
        return None
    return SimulationFault(message, "sdk_control_unavailable", operation="reset")
