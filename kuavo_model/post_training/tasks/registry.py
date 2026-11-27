"""Resolve explicit (inference_env, task_name) selections without importing ROS."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import importlib
from pathlib import Path
import re

import yaml


HERE = Path(__file__).resolve().parent
DEFAULT_INFERENCE_ENV = "real"


def resolve_inference_env(value=None):
    """Omitted mode means real hardware; simulation always requires explicit opt-in."""
    if value is None:
        return DEFAULT_INFERENCE_ENV
    if value not in ("real", "sim"):
        raise ValueError("environment.inference_env must be 'real' or explicitly 'sim'")
    return value


def require_simulation(environment, context):
    """Guard simulation-only implementations before any ROS or process side effects."""
    if not isinstance(environment, dict) or resolve_inference_env(environment.get("inference_env")) != "sim":
        raise ValueError(f"{context} is simulation-only; explicitly set environment.inference_env: sim")


def require_simulation_deployment(environment, context):
    """Native deployment YAML must explicitly select both sim and real: false."""
    require_simulation(environment, context)
    if environment.get("real", True) is not False:
        raise ValueError(f"{context} requires explicit simulation deployment real: false")


@dataclass(frozen=True)
class TaskRegistration:
    config_path: Path
    environment_factory: str


# Factories are registered in code, never imported from a user-supplied YAML.
TASKS = {
    ("sim", "icra_task1"): TaskRegistration(
        HERE / "sim/icra_task1.yaml",
        "post_training.environments.sim_icra_task1:SimICRATask1Environment",
    ),
}


def get_task_registration(inference_env, task_name):
    inference_env = resolve_inference_env(inference_env)
    if not isinstance(task_name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", task_name):
        raise ValueError("environment.task_name must be explicit, for example 'icra_task1'")
    key = (inference_env, task_name)
    if key not in TASKS:
        if inference_env == "real":
            raise NotImplementedError(
                f"Online real task {task_name!r} is not implemented. A real episode lifecycle, "
                "reward source and environment backend must be registered; simulation is not a fallback."
            )
        available = ", ".join(name for mode, name in TASKS if mode == inference_env)
        raise ValueError(f"Unknown {inference_env} task {task_name!r}; registered tasks: {available}")
    return TASKS[key]


@dataclass(frozen=True)
class TaskDefinition:
    registration: TaskRegistration
    config_path: Path
    definition: dict

    @property
    def inference_env(self):
        return self.definition["inference_env"]

    @property
    def task_name(self):
        return self.definition["task_name"]

    def validate_deployment(self, deployment, spec, environment):
        env = deployment.env
        for name, expected in self.definition["deployment"].items():
            actual = getattr(env, name)
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError(
                    f"Selected task {self.inference_env}/{self.task_name} requires deployment "
                    f"env.{name}={expected!r}, got {actual!r}. Check the cloned LeTools deploy config."
                )
        dimensions = self.definition["dimensions"]
        if spec.state_dim != dimensions["state"] or spec.action_dim != dimensions["action"]:
            raise ValueError(f"Task state/action dimensions must match {dimensions}")
        if env.ros_rate != environment["control_hz"] or spec.control_hz != env.ros_rate:
            raise ValueError("environment.control_hz must equal the original deployment ros_rate")
        cameras = {"observation.images." + key for key in env.obs_key_map if "cam" in key}
        missing = set(spec.image_keys) - cameras
        if missing:
            raise ValueError(f"Checkpoint cameras are missing from the deployment mapping: {sorted(missing)}")

    def load_and_validate_deployment(self, cfg, spec):
        from kuavo_deploy.config import load_kuavo_config

        deployment = load_kuavo_config(cfg["environment"]["deploy_config"])
        self.validate_deployment(deployment, spec, cfg["environment"])
        return deployment

    def create_environment(self, cfg, adapter, deployment):
        module_name, class_name = self.registration.environment_factory.split(":")
        factory = getattr(importlib.import_module(module_name), class_name)
        return factory(cfg, adapter, task_definition=self, deployment=deployment)


def resolve_task(inference_env, task_name, task_config=None):
    inference_env = resolve_inference_env(inference_env)
    registration = get_task_registration(inference_env, task_name)
    path = Path(task_config).expanduser().resolve() if task_config else registration.config_path
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    expected = {"inference_env", "task_name", "deployment", "dimensions", "environment", "reward"}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(f"Task definition {path} must contain exactly {sorted(expected)}")
    if data["inference_env"] != inference_env or data["task_name"] != task_name:
        raise ValueError(f"Task definition identity does not match selected {inference_env}/{task_name}: {path}")
    for section in ("deployment", "dimensions", "environment", "reward"):
        if not isinstance(data[section], dict):
            raise TypeError(f"Task definition {section} must be a mapping")
    required_deployment = {
        "inference_env", "env_name", "real", "platform_type", "which_arm", "eef_type", "control_mode", "only_arm"
    }
    if set(data["deployment"]) != required_deployment:
        raise ValueError(f"Task deployment requirements must contain exactly {sorted(required_deployment)}")
    deployment = data["deployment"]
    if (deployment["inference_env"] != inference_env
            or type(deployment["real"]) is not bool or deployment["real"] != (inference_env == "real")
            or deployment["env_name"] != {"sim": "Kuavo-Sim", "real": "Kuavo-Real"}[inference_env]):
        raise ValueError("Task deployment mode must agree with inference_env")
    for name in ("platform_type", "which_arm", "eef_type", "control_mode"):
        if not isinstance(deployment[name], str):
            raise TypeError(f"Task deployment.{name} must be a string")
    if type(deployment["only_arm"]) is not bool:
        raise TypeError("Task deployment.only_arm must be a boolean")
    if set(data["dimensions"]) != {"state", "action"} or any(
            type(value) is not int or value < 1 for value in data["dimensions"].values()):
        raise ValueError("Task dimensions must contain positive integer state/action sizes")
    reserved = {"inference_env", "task_name", "task_config", "deploy_config"} & set(data["environment"])
    if reserved:
        raise ValueError(f"Task defaults cannot replace task selection or deploy_config: {sorted(reserved)}")
    return TaskDefinition(registration, path, deepcopy(data))
