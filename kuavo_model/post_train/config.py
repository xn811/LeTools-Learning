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
    if base.get("type") != "act" or policy.get("type") != "ppo":
        raise ValueError("This release supports base.type=act and policy.type=ppo")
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
        "epochs",
        "minibatch_size",
    ):
        _positive_int(policy.get(key), f"policy.{key}")
    for key in ("sim", "real"):
        if not isinstance(env.get(key, {}).get("deploy"), dict):
            raise ValueError(f"env.{key}.deploy must be a mapping")
    for key in ("gamma", "gae_lambda"):
        if not 0 < float(policy[key]) <= 1:
            raise ValueError(f"policy.{key} must be in (0, 1]")
    for key in ("actor_lr", "critic_lr", "initial_std", "clip_ratio", "target_kl"):
        if not 0 < float(policy[key]) < float("inf"):
            raise ValueError(f"policy.{key} must be finite and positive")
    if not math.exp(-6.0) <= float(policy["initial_std"]) <= 1:
        raise ValueError("policy.initial_std must be between exp(-6) and 1")
    if not 0 < float(policy["clip_ratio"]) < 1:
        raise ValueError("policy.clip_ratio must be in (0, 1)")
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
