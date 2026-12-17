from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/post_train/act_ppo.yaml"


@dataclass(frozen=True)
class Settings:
    base: dict[str, Any]
    policy: dict[str, Any]
    env: dict[str, Any]
    data_augmentation: dict[str, Any]
    output_root: Path
    seed: int

    @property
    def algorithm(self) -> str:
        return self.policy["type"]

    @property
    def backend(self) -> str:
        return self.env["backend"]

    @property
    def backend_config(self) -> dict[str, Any]:
        return self.env[self.backend]


def load_settings(path: Path) -> Settings:
    with path.open(encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a configuration mapping")
    for section in ("base", "policy", "env", "data_augmentation"):
        if not isinstance(raw.get(section), dict):
            raise ValueError(f"{section} must be a mapping")
    base, policy, env, augmentation = (
        raw[key] for key in ("base", "policy", "env", "data_augmentation")
    )
    if base.get("type") != "act" or policy.get("type") not in {"ppo", "sac"}:
        raise ValueError("post_train requires base.type=act and policy.type=ppo or sac")
    if env.get("backend") not in {"sim", "real"}:
        raise ValueError("env.backend must be sim or real")
    for key in ("max_episode_steps", "ready_timeout_s"):
        _positive_int(env.get(key), f"env.{key}")
    if "max_episode_duration_s" in env:
        _positive_int(env["max_episode_duration_s"], "env.max_episode_duration_s")
    for key in (
        "min_steps_per_update",
        "updates",
        "checkpoint_every_updates",
        "minibatch_size",
    ):
        _positive_int(policy.get(key), f"policy.{key}")
    for key in ("sim", "real"):
        if not isinstance(env.get(key, {}).get("deploy"), dict):
            raise ValueError(f"env.{key}.deploy must be a mapping")
    _probability(policy["gamma"], "policy.gamma")
    for key in ("actor_lr", "critic_lr", "initial_std"):
        _positive_float(policy[key], f"policy.{key}")
    if not math.exp(-6.0) <= float(policy["initial_std"]) <= 1:
        raise ValueError("policy.initial_std must be between exp(-6) and 1")
    if policy["type"] == "ppo":
        _positive_int(policy.get("epochs"), "policy.epochs")
        _probability(policy["gae_lambda"], "policy.gae_lambda")
        _positive_float(policy["target_kl"], "policy.target_kl")
        if not 0 < float(policy["clip_ratio"]) < 1:
            raise ValueError("policy.clip_ratio must be in (0, 1)")
    else:
        _validate_sac(policy)
    for key in ("success_reward", "failure_reward"):
        if not math.isfinite(float(env[key])):
            raise ValueError(f"env.{key} must be finite")
        env[key] = float(env[key])
    for key in ("rollout_episodes", "act_steps"):
        _positive_int(augmentation.get(key), f"data_augmentation.{key}")
    if (
        type(augmentation.get("sample_drop")) is not int
        or augmentation["sample_drop"] < 0
    ):
        raise ValueError("data_augmentation.sample_drop must be a nonnegative integer")
    if not isinstance(augmentation.get("enabled"), bool):
        raise ValueError("data_augmentation.enabled must be a boolean")
    if augmentation["enabled"]:
        if env["backend"] != "sim":
            raise ValueError("Automatic data augmentation requires env.backend=sim")
        _positive_int(
            augmentation.get("after_actor_updates"),
            "data_augmentation.after_actor_updates",
        )
        if augmentation["after_actor_updates"] > policy["updates"]:
            raise ValueError(
                "The augmentation trigger exceeds the configured update budget"
            )
        if not augmentation.get("expert_dataset"):
            raise ValueError(
                "Automatic data augmentation requires data_augmentation.expert_dataset"
            )
    return Settings(
        base,
        policy,
        env,
        augmentation,
        Path(raw["output_root"]).expanduser(),
        int(raw["seed"]),
    )


def _positive_int(value: Any, label: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")


def _positive_float(value: Any, label: str) -> None:
    if not 0 < float(value) < float("inf"):
        raise ValueError(f"{label} must be finite and positive")


def _probability(value: Any, label: str) -> None:
    if not 0 < float(value) <= 1:
        raise ValueError(f"{label} must be in (0, 1]")


def _validate_sac(policy: dict) -> None:
    for key in (
        "replay_capacity",
        "warmup_chunks",
        "updates_per_chunk",
        "eval_episodes",
    ):
        _positive_int(policy.get(key), f"policy.{key}")
    for key in ("temperature_lr", "temperature_init", "grad_clip_norm"):
        _positive_float(policy[key], f"policy.{key}")
    _probability(policy["tau"], "policy.tau")
    if not math.isfinite(float(policy["target_entropy"])):
        raise ValueError("policy.target_entropy must be finite")
    if policy["actor_state_sampling"] not in {"success_only", "all"}:
        raise ValueError("policy.actor_state_sampling must be success_only or all")
    if policy["warmup_chunks"] > policy["replay_capacity"]:
        raise ValueError("policy.warmup_chunks exceeds policy.replay_capacity")
    hidden_dims = policy.get("critic_hidden_dims")
    if not isinstance(hidden_dims, list) or not hidden_dims:
        raise ValueError("policy.critic_hidden_dims must be a nonempty list")
    for size in hidden_dims:
        _positive_int(size, "policy.critic_hidden_dims entry")
