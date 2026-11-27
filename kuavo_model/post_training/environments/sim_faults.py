"""Explicit simulator sim_faults; ordinary task failures are valid rollout data."""

RECOVERABLE_CODES = frozenset({"stale_observations", "generation_changed"})


class SimulationFault(RuntimeError):
    def __init__(self, message, code, *, env_id=None, operation=None):
        if code not in RECOVERABLE_CODES:
            raise ValueError("Unknown simulator recovery code")
        super().__init__(message)
        self.code, self.env_id, self.operation = code, env_id, operation

    def details(self):
        return {"code": self.code, "env_id": self.env_id, "operation": self.operation}
