"""Shared actor/value optimization; all advantages come from online GAE."""

from __future__ import annotations

import math

import torch

from ...common.losses import value_regression_loss
from ...common.optimization import backward_step, parameters_from_groups
from .rollout_buffer import minibatch


class PPOTrainer:
    def __init__(self, adapter, critic, objective, cfg):
        self.adapter, self.critic, self.objective = adapter, critic, objective
        self.cfg = cfg["ppo"]
        self.device = adapter.device
        groups = adapter.get_parameter_groups(self.cfg["actor_lr"])
        self.actor_parameters = parameters_from_groups(groups)
        self.critic_parameters = [p for p in critic.parameters() if p.requires_grad]
        if {id(p) for p in self.actor_parameters} & {id(p) for p in self.critic_parameters}:
            raise ValueError("v1 actor and value critic must have independent parameters")
        if not self.critic_parameters:
            raise ValueError("Value critic has no trainable parameters")
        self.actor_optimizer = torch.optim.Adam(groups, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(
            self.critic_parameters, lr=self.cfg["critic_lr"], eps=1e-5
        )

    @torch.no_grad()
    def verify_behavior_probabilities(self, batch):
        worst = 0.0
        worst_location = None
        size = self.cfg["minibatch_size"]
        count = batch["advantages"].numel()
        for start in range(0, count, size):
            part = minibatch(batch, slice(start, min(start + size, count)))
            for index in self.objective.term_indices(part["sample"]):
                current = self.adapter.evaluate_log_prob(part["observation"], part["sample"], index).log_prob
                old = part["sample"].old_log_prob[:, index].to(self.device)
                error = (current - old).abs()
                if not torch.isfinite(error).all():
                    raise FloatingPointError("Nonfinite likelihood during behavior identity check")
                maximum = float(error.max())
                if maximum > worst:
                    row = int(error.argmax())
                    worst = maximum
                    worst_location = {
                        "transition": start + row, "probability_term": index,
                        "batch_size": int(error.numel()),
                        "old_log_prob": float(old[row]), "recomputed_log_prob": float(current[row]),
                    }
                    times = part["sample"].auxiliary.get("timesteps")
                    if times is not None:
                        worst_location["denoising_timestep"] = int(times[row, index])
        # This tolerance is on log ratios, before any actor or encoder update.
        if worst > self.cfg["initial_ratio_tolerance"]:
            raise RuntimeError(
                f"Behavior likelihood mismatch: max abs log ratio={worst:.6g}. "
                f"Worst sample: {worst_location}. "
                "Check preprocessing, dropout, scheduler, history and policy versions."
            )
        return worst

    def update(self, rollout, update_index):
        batch = rollout.batch(self.cfg["gamma"], self.cfg["gae_lambda"], self.cfg["normalize_advantage"])
        identity_error = self.verify_behavior_probabilities(batch)
        warmup = update_index <= self.cfg["critic_warmup_updates"]
        metrics, value_losses, actor_grad_norms, critic_grad_norms = [], [], [], []
        actor_stopped = warmup
        count = batch["advantages"].numel()
        available_terms = len(self.objective.term_indices(batch["sample"]))
        actor_transitions, actor_pairs, actor_terms, critic_transitions = set(), set(), set(), set()
        actor_pair_updates = 0
        stop = {"epoch": None, "minibatch": None, "term_index": None,
                "denoising_timestep": None, "kl": None, "transition_indices": []}
        for _epoch in range(self.cfg["epochs"]):
            permutation = torch.randperm(count)
            for start in range(0, count, self.cfg["minibatch_size"]):
                indices = permutation[start:start + self.cfg["minibatch_size"]]
                part = minibatch(batch, indices)
                transition_indices = indices.tolist()
                if not actor_stopped:
                    for index in self.objective.term_indices(part["sample"]):
                        loss, row = self.objective.loss(self.adapter, part, index, self.cfg)
                        metrics.append(row)
                        target = self.cfg["target_kl"]
                        if target is not None and row["approx_kl"] > 1.5 * target:
                            actor_stopped = True
                            times = part["sample"].auxiliary.get("timesteps")
                            stop = {"epoch": _epoch + 1,
                                    "minibatch": start // self.cfg["minibatch_size"] + 1,
                                    "term_index": index,
                                    "denoising_timestep": int(times[0, index]) if times is not None else None,
                                    "kl": row["approx_kl"], "transition_indices": transition_indices}
                            break
                        actor_grad_norms.append(backward_step(
                            loss, self.actor_optimizer, self.actor_parameters, self.cfg["max_grad_norm"]
                        ))
                        self.adapter.after_actor_update()
                        # Count only samples included in applied optimizer
                        # steps. A KL-rejected term is inspected, not trained.
                        # These are selection counts, not claims that every
                        # sample contributed a nonzero gradient after clipping.
                        actor_transitions.update(transition_indices)
                        actor_terms.add(index)
                        actor_pairs.update((transition, index) for transition in transition_indices)
                        actor_pair_updates += len(transition_indices)
                predicted = self.critic(part["observation"])
                value_loss = value_regression_loss(
                    predicted, part["value_targets"].to(self.device),
                    part["old_values"].to(self.device), self.cfg["value_clip"]
                )
                critic_grad_norms.append(backward_step(
                    value_loss, self.critic_optimizer, self.critic_parameters, self.cfg["max_grad_norm"]
                ))
                critic_transitions.update(transition_indices)
                value_losses.append(float(value_loss.detach()))
        def average(values):
            return sum(values) / len(values) if values else 0.0

        summary = {key: average([row[key] for row in metrics]) for key in (
            "actor_loss", "entropy", "reference_penalty", "approx_kl", "ratio_mean", "clip_fraction")}
        summary.update(
            value_loss=average(value_losses), initial_log_ratio_error=identity_error,
            actor_grad_norm=average(actor_grad_norms), critic_grad_norm=average(critic_grad_norms),
            actor_optimizer_steps=len(actor_grad_norms), critic_optimizer_steps=len(critic_grad_norms),
            critic_warmup=warmup, actor_kl_early_stop=actor_stopped and not warmup,
            approx_kl_max=max([row["approx_kl"] for row in metrics], default=0.0),
            actor_unique_transitions=len(actor_transitions), actor_transition_coverage=len(actor_transitions) / count,
            actor_probability_terms=available_terms, actor_probability_terms_updated=len(actor_terms),
            actor_unique_transition_term_pairs=len(actor_pairs),
            actor_term_pair_coverage=len(actor_pairs) / (count * available_terms),
            actor_transition_term_updates=actor_pair_updates,
            critic_unique_transitions=len(critic_transitions),
            critic_transition_coverage=len(critic_transitions) / count,
            actor_stop_epoch=stop["epoch"], actor_stop_minibatch=stop["minibatch"],
            actor_stop_term_index=stop["term_index"], actor_stop_denoising_timestep=stop["denoising_timestep"],
            actor_stop_kl=stop["kl"], actor_stop_transition_indices=stop["transition_indices"],
            ratio_max=max([row["ratio_max"] for row in metrics], default=1.0),
            reference_penalty_name=self.objective.reference_penalty_name,
            transitions=count,
        )
        if any(isinstance(v, float) and not math.isfinite(v) for v in summary.values()):
            raise FloatingPointError(f"Nonfinite PPO metrics: {summary}")
        return summary

    def state_dict(self):
        return {"adapter": self.adapter.state_dict(), "critic": self.critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict()}

    def load_state_dict(self, state):
        self.adapter.load_state_dict(state["adapter"], strict=True)
        self.critic.load_state_dict(state["critic"], strict=True)
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.adapter.after_actor_update()
        self.critic.eval()
