"""Twin-Q SAC engine for the frozen-base residual actor.

Entropy backup, physical-step discounts and replay persistence are explicit here.
"""

import math
import time

import torch

from .networks import Temperature
from .objective import bellman_target
from .replay_buffer import ReplayBuffer
from ...common.optimization import backward_step, parameters_from_groups


class SACTrainer:
    def __init__(self, adapter, critic, objective, cfg):
        self.adapter, self.critic, self.objective = adapter, critic, objective
        self.cfg, self.device = cfg["sac"], adapter.device
        self.target = critic.target_copy()
        groups = adapter.get_parameter_groups(self.cfg["actor_lr"])
        self.actor_parameters = parameters_from_groups(groups)
        self.critic_parameters = [p for p in critic.parameters() if p.requires_grad]
        if {id(p) for p in self.actor_parameters} & {id(p) for p in self.critic_parameters}:
            raise ValueError("SAC actor and Q parameters must be independent")
        self.actor_optimizer = torch.optim.Adam(groups)
        self.critic_optimizer = torch.optim.Adam(self.critic_parameters, lr=self.cfg["critic_lr"])
        self.temperature = Temperature(self.cfg["initial_temperature"], self.device)
        self.temperature_optimizer = torch.optim.Adam(
            self.temperature.parameters(), lr=self.cfg["temperature_lr"]
        )
        self.replay = ReplayBuffer(self.cfg["replay_capacity"], cfg["runtime"]["seed"] + 1)
        self.gradient_steps = self.actor_steps = 0
        self.update_credit = 0.0
        dimension = math.prod(adapter.critic_action_shape)
        self.target_entropy = self.cfg["target_entropy"]
        if self.target_entropy is None:
            self.target_entropy = -float(dimension)

    def bind_storage(self, root):
        self.replay.bind(root)

    def preflight(self, observation):
        context = self.adapter.prepare_context(observation)
        with torch.enable_grad():
            draw = self.adapter.sample_for_update(observation, context)
            self.objective.check(draw)
            qs = self.critic(observation, draw.actions)
            if qs.shape != (2, draw.actions.shape[0]) or not torch.isfinite(qs).all():
                raise FloatingPointError("SAC twin-Q preflight failed")
            loss = self.objective.actor_loss(qs, draw, self.temperature())
            gradients = torch.autograd.grad(loss, self.actor_parameters, allow_unused=True)
            if any(
                gradient is not None and not torch.isfinite(gradient).all()
                for gradient in gradients
            ):
                raise FloatingPointError("SAC actor probe produced nonfinite gradients")
            nonzero = sum(
                gradient is not None and bool(gradient.abs().sum() > 0) for gradient in gradients
            )
            if not nonzero:
                raise RuntimeError("SAC actor probe has no nonzero trainable gradient")
        return {
            "entropy_kind": draw.entropy_kind,
            "critic_action_shape": list(self.adapter.critic_action_shape),
            "entropy_probe": float(draw.entropy.detach().mean()),
            "replay_capacity": self.replay.capacity,
            "actor_gradient_parameters": nonzero,
            "target_entropy": self.target_entropy,
            "optimizer_steps": 0,
        }

    def update(self, collection, update_index):
        started = time.monotonic()
        for transition in collection.transitions:
            self.replay.append(transition)
        self.update_credit += len(collection) * self.cfg["updates_per_transition"]
        ready = len(self.replay) >= self.cfg["learning_starts"]
        updates = int(self.update_credit) if ready else 0
        # Warmup data does not create a burst of deferred optimizer updates.
        self.update_credit = self.update_credit - updates if ready else 0.0
        losses, actor_losses, entropies = [], [], []
        for _ in range(updates):
            batch = self.replay.sample(self.cfg["batch_size"], self.device)
            with torch.no_grad():
                draw = self.adapter.sample_for_update(
                    batch["next_observation"], batch["next_context"]
                )
                value = self.objective.soft_value(
                    self.target(batch["next_observation"], draw.actions),
                    draw,
                    self.temperature(),
                    self.cfg["backup_entropy"],
                )
                target = bellman_target(
                    batch["rewards"], batch["terminated"], batch["steps"], value, self.cfg["gamma"]
                )
            predicted = self.critic(batch["observation"], batch["actions"])
            critic_loss = (predicted - target.unsqueeze(0)).square().mean()
            backward_step(
                critic_loss,
                self.critic_optimizer,
                self.critic_parameters,
                self.cfg["max_grad_norm"],
            )
            losses.append(float(critic_loss.detach()))
            with torch.no_grad():
                for target_parameter, parameter in zip(
                    self.target.parameters(), self.critic.parameters()
                ):
                    target_parameter.lerp_(parameter, self.cfg["tau"])
                for target_buffer, buffer in zip(self.target.buffers(), self.critic.buffers()):
                    target_buffer.copy_(buffer)
            self.gradient_steps += 1
            if self.gradient_steps % self.cfg["actor_update_interval"]:
                continue
            flags = [parameter.requires_grad for parameter in self.critic.parameters()]
            self.critic.requires_grad_(False)
            try:
                draw = self.adapter.sample_for_update(batch["observation"], batch["context"])
                loss = self.objective.actor_loss(
                    self.critic(batch["observation"], draw.actions), draw, self.temperature()
                )
                backward_step(
                    loss, self.actor_optimizer, self.actor_parameters, self.cfg["max_grad_norm"]
                )
                self.adapter.after_actor_update()
            finally:
                for parameter, flag in zip(self.critic.parameters(), flags):
                    parameter.requires_grad_(flag)
            if self.cfg["learn_temperature"]:
                temperature_loss = self.temperature.loss(draw.entropy, self.target_entropy)
                backward_step(
                    temperature_loss,
                    self.temperature_optimizer,
                    list(self.temperature.parameters()),
                    self.cfg["max_grad_norm"],
                )
                with torch.no_grad():
                    self.temperature.log_alpha.clamp_(-20, 5)
            actor_losses.append(float(loss.detach()))
            entropies.append(float(draw.entropy.detach().mean()))
            self.actor_steps += 1

        def mean(values):
            return sum(values) / len(values) if values else 0.0

        metrics = {
            "critic_loss": mean(losses),
            "actor_loss": mean(actor_losses),
            "entropy": mean(entropies),
            "entropy_kind": self.objective.entropy_kind,
            "temperature": float(self.temperature().detach()),
            "replay_size": len(self.replay),
            "new_transitions": len(collection),
            "critic_optimizer_steps": updates,
            "actor_optimizer_steps": len(actor_losses),
            "total_critic_optimizer_steps": self.gradient_steps,
            "total_actor_optimizer_steps": self.actor_steps,
            "learning_started": ready,
            "outer_update": update_index,
            "learning_seconds": time.monotonic() - started,
        }
        if any(isinstance(value, float) and not math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f"Nonfinite SAC metrics: {metrics}")
        return metrics

    def state_dict(self):
        actor = (
            self.adapter.learning_state_dict()
            if hasattr(self.adapter, "learning_state_dict")
            else self.adapter.state_dict()
        )
        return {
            "format_version": 1,
            "adapter": actor,
            "critic": self.critic.state_dict(),
            "target": self.target.state_dict(),
            "temperature": self.temperature.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "temperature_optimizer": self.temperature_optimizer.state_dict(),
            "replay": self.replay.state_dict(),
            "gradient_steps": self.gradient_steps,
            "actor_steps": self.actor_steps,
            "update_credit": self.update_credit,
            "entropy_kind": self.objective.entropy_kind,
        }

    def load_state_dict(self, state):
        if state.get("format_version") != 1 or state["entropy_kind"] != self.objective.entropy_kind:
            raise ValueError("SAC recovery objective/format changed")
        if hasattr(self.adapter, "load_learning_state_dict"):
            self.adapter.load_learning_state_dict(state["adapter"])
        else:
            self.adapter.load_state_dict(state["adapter"], strict=True)
        for name in (
            "critic",
            "target",
            "temperature",
            "actor_optimizer",
            "critic_optimizer",
            "temperature_optimizer",
        ):
            getattr(self, name).load_state_dict(state[name])
        self.replay.load_state_dict(state["replay"])
        self.gradient_steps, self.actor_steps = state["gradient_steps"], state["actor_steps"]
        self.update_credit = state["update_credit"]
        self.adapter.after_actor_update()
        self.critic.eval()
        self.target.eval()

    def save_replay_manifest(self, directory):
        self.replay.save_manifest(directory)

    def prune_storage(self, root):
        self.replay.prune(root)
