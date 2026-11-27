"""RL-100-style PPO: update each stochastic denoising transition separately."""

from .objective import clipped_actor_loss


class DiffusionPPO:
    reference_penalty_name = "conditional_denoising_gaussian_kl"

    def term_indices(self, sample):
        mask = sample.term_mask
        if not (mask == mask[:1]).all():
            raise ValueError("Mixed denoising schedules in one on-policy batch")
        indices = mask[0].nonzero(as_tuple=False).flatten().tolist()
        if not indices:
            raise ValueError("No stochastic denoising transitions available to PPO")
        return indices

    def loss(self, adapter, batch, term_index, cfg):
        term = adapter.evaluate_log_prob(batch["observation"], batch["sample"], term_index)
        # Each denoising step uses the same environment/chunk-level GAE.
        # Do not multiply all denoising ratios into a new joint PPO objective.
        return clipped_actor_loss(term, batch["sample"].old_log_prob[:, term_index], batch["advantages"], cfg)
