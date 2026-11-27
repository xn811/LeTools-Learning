"""ICRA Task1 simulation reward; simulator success is not a real-hardware oracle."""

from .base_reward import Reward
from .reward_terms import control_step_penalty, success_event_reward


class SimICRATask1Reward(Reward):
    def __init__(self, success=1.0, step_penalty=0.0):
        self.success_weight = float(success)
        self.step_penalty_weight = float(step_penalty)
        self.reset()

    def reset(self):
        self.awarded_success = False

    def compute(self, success, physical_step=True):
        first = bool(success and not self.awarded_success)
        self.awarded_success = self.awarded_success or first
        terms = {
            "success_reward": success_event_reward(first, self.success_weight),
            "step_penalty": control_step_penalty(physical_step, self.step_penalty_weight),
        }
        return sum(terms.values()), terms
