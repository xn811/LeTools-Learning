"""Execute a prefix sequentially and preserve every control-step observation."""

from __future__ import annotations

import torch

from .base_env import PostTrainingEnvironment
from ..common.observation import ObservationHistory
from ..common.transitions import StepResult


class ChunkEnvironment(PostTrainingEnvironment):
    def __init__(self, bridge, spec, feature_shapes, reward, settings, gamma):
        self.bridge, self.spec, self.reward = bridge, spec, reward
        self.history = ObservationHistory(spec, feature_shapes)
        self.settings, self.gamma = settings, float(gamma)
        self.steps = 0
        self.done = True
        self.video_recorder = None

    def set_video_recorder(self, recorder):
        self.video_recorder = recorder

    def reset(self, seed=None):
        observation = self.bridge.prepare_episode(seed)
        self.steps = 0
        self.reward.reset()
        initial = self.history.reset(observation)
        if self.video_recorder is not None:
            self.video_recorder.capture(self.history.frames[-1], physical_step=0)
        self.bridge.start()
        self.done = False
        return initial

    def step(self, action_chunk):
        if self.done:
            raise RuntimeError("Reset the environment before sending actions")
        actions = torch.as_tensor(action_chunk).detach().cpu()
        if tuple(actions.shape) != (1, self.spec.n_action_steps, self.spec.action_dim):
            raise ValueError("Action chunk shape differs from the native deployment contract")
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Nonfinite actor action")
        self.bridge.check_health()
        # Bool success messages are asynchronous. If one arrived at the last
        # boundary, do not send a new sampled chunk; the collector merges this
        # zero-action event into the preceding transition in this episode.
        pending_success = self.bridge.success()
        pending_timeout = self.bridge.elapsed() >= self.settings["max_episode_seconds"]
        if pending_success or pending_timeout:
            reward, terms = self.reward.compute(pending_success, physical_step=False)
            self.done = True
            return StepResult(
                self.history.snapshot(), reward, pending_success, not pending_success,
                0, {"success": pending_success, "stop_reason": "success" if pending_success else "time_limit",
                    "late_boundary": True, "reward_terms": terms},
            )
        cumulative_reward, clipped, commanded = 0.0, 0, []
        term_totals = {}
        final = self.history.snapshot()
        success = truncated = False
        executed = 0
        for index in range(self.spec.n_action_steps):
            raw, info = self.bridge.step(actions[0, index].numpy())
            final = self.history.append(raw)
            self.steps += 1
            if self.video_recorder is not None:
                self.video_recorder.capture(self.history.frames[-1], physical_step=self.steps)
            executed += 1
            clipped += info["clipped_action_dimensions"]
            commanded.append(info["commanded_action"])
            limit = (self.steps >= self.settings["max_episode_steps"]
                     or self.bridge.elapsed() >= self.settings["max_episode_seconds"])
            last = index == self.spec.n_action_steps - 1
            grace = self.settings["success_grace_seconds"] if last or limit else 0.0
            success = self.bridge.success(grace=grace)
            step_reward, terms = self.reward.compute(success)
            cumulative_reward += self.gamma ** index * step_reward
            for key, value in terms.items():
                term_totals[key] = term_totals.get(key, 0.0) + value
            truncated = bool(limit and not success)
            if success or truncated:
                break
        self.done = bool(success or truncated)
        return StepResult(
            final, cumulative_reward, success, truncated, executed,
            {"success": success, "stop_reason": "success" if success else ("time_limit" if truncated else "running"),
             "clipped_action_dimensions": clipped, "commanded_actions": commanded,
             "reward_terms": term_totals, "episode_steps": self.steps, "elapsed_seconds": self.bridge.elapsed()},
        )

    def finish_episode(self):
        self.done = True
        self.bridge.finish_episode()

    def close(self):
        self.done = True
        self.bridge.close()
