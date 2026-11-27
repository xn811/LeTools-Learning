"""Clipped actor objective shared after policy-specific likelihood evaluation."""

import torch


def clipped_actor_loss(term, old_log_prob, advantages, cfg):
    old_log_prob = old_log_prob.to(term.log_prob.device)
    advantages = advantages.to(term.log_prob.device)
    log_ratio = term.log_prob - old_log_prob
    if not torch.isfinite(log_ratio).all():
        raise FloatingPointError("Nonfinite PPO log ratio")
    # Fail instead of silently clipping likelihoods or changing the objective.
    if log_ratio.max() > 60:
        raise FloatingPointError("PPO likelihood ratio overflow; inspect rollout identity and learning rate")
    ratio = log_ratio.exp()
    surrogate = torch.minimum(
        ratio * advantages,
        ratio.clamp(1 - cfg["clip_ratio"], 1 + cfg["clip_ratio"]) * advantages,
    )
    approximate_kl = (torch.expm1(log_ratio) - log_ratio).mean()
    actor_loss = -surrogate.mean()
    loss = (actor_loss - cfg["entropy_coef"] * term.entropy.mean()
            + cfg["old_kl_coef"] * approximate_kl
            + cfg["reference_coef"] * term.reference_penalty.mean())
    metrics = {
        "actor_loss": float(actor_loss.detach()),
        "entropy": float(term.entropy.detach().mean()),
        "reference_penalty": float(term.reference_penalty.detach().mean()),
        "approx_kl": float(approximate_kl.detach()),
        "ratio_mean": float(ratio.detach().mean()),
        "ratio_max": float(ratio.detach().max()),
        "clip_fraction": float(((ratio - 1).abs() > cfg["clip_ratio"]).float().mean()),
    }
    return loss, metrics
