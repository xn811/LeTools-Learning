"""CPU isolation for the existing two/four-environment simulator runtime."""

PARALLEL_ENV_COUNTS = (2, 4)
MIN_SIMULATOR_CPUS = 3


def validate_cpu_assignments(assignments, allowed):
    selected = [set(value) for value in assignments]
    if len(selected) not in PARALLEL_ENV_COUNTS or any(len(value) < MIN_SIMULATOR_CPUS for value in selected):
        raise ValueError("Supply two or four disjoint CPU assignments, each with at least three CPUs")
    allowed, used = set(allowed), set()
    for value in selected:
        if (
            any(type(cpu) is not int or cpu < 0 for cpu in value)
            or value & used
            or not value <= allowed
        ):
            raise ValueError("Simulator CPU assignments overlap or include unavailable CPUs")
        used.update(value)
    learner = sorted(allowed - used)
    if not learner:
        raise ValueError("Reserve CPU capacity for the learner and ROS RPC workers")
    return selected, learner
