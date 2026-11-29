"""Twin-Q SAC objectives in the actor's declared residual entropy coordinates."""

import torch


class SACObjective:
    def __init__(self, entropy_kind, actor_q_reduction="mean"):
        self.entropy_kind = entropy_kind
        self.actor_q_reduction = actor_q_reduction

    def check(self, draw):
        if draw.entropy_kind != self.entropy_kind:
            raise ValueError("Actor entropy definition changed")
        if (
            draw.entropy.ndim != 1
            or not torch.isfinite(draw.entropy).all()
            or not torch.isfinite(draw.actions).all()
        ):
            raise FloatingPointError("Nonfinite SAC action or entropy")

    def actor_loss(self, qs, draw, temperature):
        self.check(draw)
        value = qs.mean(0) if self.actor_q_reduction == "mean" else qs.min(0).values
        return -(value + temperature.detach() * draw.entropy).mean()

    def soft_value(self, qs, draw, temperature, backup_entropy):
        self.check(draw)
        return qs.min(0).values + (temperature * draw.entropy if backup_entropy else 0.0)


def bellman_target(rewards, terminated, physical_steps, soft_value, gamma):
    return rewards + (gamma**physical_steps) * (~terminated).float() * soft_value
