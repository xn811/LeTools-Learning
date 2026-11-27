"""Small reward terms with explicit units."""


def success_event_reward(first_success, weight):
    return float(weight) if first_success else 0.0


def control_step_penalty(physical_step, weight):
    return -float(weight) if physical_step else 0.0
