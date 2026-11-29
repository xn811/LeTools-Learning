"""Residual SAC assembly; shared Q and optimization code stay independent."""

from .objective import SACObjective


def create_objective(adapter, settings):
    if adapter.entropy_kind != "unit_residual_conditional":
        raise TypeError("Residual SAC requires a frozen-base residual actor")
    return SACObjective(adapter.entropy_kind, settings["actor_q_reduction"])
