"""Strict configuration for Diffusion PPO and residual SAC."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import re

import yaml

from .tasks.registry import DEFAULT_INFERENCE_ENV, get_task_registration, resolve_inference_env, resolve_task
from .common.parallel import PARALLEL_ENV_COUNTS
from .registry import validate_selection


DEFAULTS = {
    "source_repo": None,       # Reserved provenance field in config_resolved.yaml.
    # Inactive legacy fields remain readable in saved actor and recovery contracts.
    "policy": {"type": "diffusion", "pretrained_path": None, "n_action_steps": None,
               "freeze_encoder": True, "encoder_lr_scale": 0.1,
               "act_log_std_init": -3.0, "act_log_std_min": -5.0, "act_log_std_max": 1.0},
    "rl": {"algorithm": "ppo", "advantage": "gae", "residual_rl": False},
    "residual": {"hidden_dims": [256, 256], "scale": 0.05, "log_std_init": -3.0,
                 "log_std_min": -5.0, "log_std_max": 1.0, "action_low": None, "action_high": None},
    "sac": {"gamma": 0.99, "collect_min_env_steps": 512, "batch_size": 64,
            "replay_capacity": 5000, "learning_starts": 128, "updates_per_transition": 1.0,
            "actor_update_interval": 1, "actor_lr": 1.0e-4, "critic_lr": 1.0e-4,
            "temperature_lr": 1.0e-4, "initial_temperature": 0.01,
            "learn_temperature": True, "target_entropy": None, "tau": 0.005,
            "max_grad_norm": 10.0, "backup_entropy": True, "actor_q_reduction": "mean",
            "action_scale": 1.0,
            "diffusion": {"terminal_std": 0.01, "gradient_checkpointing": True,
                          "clip_denoised": False, "target_entropy": 0.0}},
    "runtime": {"device": "cuda:0", "seed": 1000},
    "parallel": {"runtime_manifest": None, "worker_timeout_seconds": 240.0},
    "environment": {"inference_env": DEFAULT_INFERENCE_ENV, "task_name": None, "task_config": None,
                    "deploy_config": None, "num_envs": 1,
                    "control_hz": 10, "max_episode_steps": 600,
                    "max_episode_seconds": 90.0, "init_timeout_seconds": 120.0,
                    "operation_timeout_seconds": 30.0, "observation_timeout_seconds": 10.0,
                    "max_observation_age_seconds": 2.0, "success_grace_seconds": 0.1,
                    "expected_simulator_node": None, "init_service": None, "reset_service": None,
                    "start_service": None, "success_topic": None, "stop_topic": None, "pause_topic": None},
    "reward": {"success": 1.0, "step_penalty": 0.0},
    "critic": {"hidden_dims": [512, 256], "freeze_encoder": True},
    "ppo": {"gamma": 0.99, "gae_lambda": 0.95, "rollout_min_env_steps": 1024,
            "epochs": 4, "minibatch_size": 16, "actor_lr": 1.0e-6, "critic_lr": 1.0e-4,
            "clip_ratio": 0.1, "value_clip": 0.2, "normalize_advantage": True,
            "max_grad_norm": 0.5, "entropy_coef": 0.0, "old_kl_coef": 0.0,
            "reference_coef": 0.0, "target_kl": 0.02,
            "initial_ratio_tolerance": 0.01, "diffusion_logprob_scope": "executed_chunk",
            "critic_warmup_updates": 1},
    "training": {"total_env_steps": 10000, "output_root": "outputs/post_training",
                 "run_name": "post_training", "save_every_updates": 1,
                 "eval_every_updates": 5, "eval_episodes": 5, "eval_seed": 2000,
                 "save_rollouts": False, "record_rollout_video": False},
    "checkpointing": {"mode": "legacy", "recovery_every_updates": 5, "keep_recovery": 2,
                      "evaluation_every_updates": 10, "evaluation_checkpoint_count": 10},
    "evaluation": {"episodes": 10, "seed": 2000, "score_directory": None, "at_checkpoints": False,
                   "checkpoint_timeout_seconds": 3600},
}


def _merge_known(defaults, provided, prefix=""):
    if not isinstance(provided, dict):
        raise TypeError(f"{prefix or 'config'} must be a mapping")
    unknown = set(provided) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown config keys at {prefix or 'root'}: {sorted(unknown)}")
    out = deepcopy(defaults)
    for key, value in provided.items():
        out[key] = _merge_known(defaults[key], value, prefix + key + ".") if isinstance(defaults[key], dict) else value
    return out


def resolve_config(provided: dict, overrides: dict | None = None, source_repo: Path | None = None) -> dict:
    # First resolve the explicit selector; then apply task defaults before all
    # training-YAML and CLI overrides. Actor family never chooses the task.
    overrides = {section: {key: value for key, value in values.items() if value is not None}
                 for section, values in (overrides or {}).items()}
    selected = _merge_known(_merge_known(DEFAULTS, provided), overrides)["environment"]
    task_path = selected["task_config"]
    if task_path:
        task_path = Path(task_path).expanduser()
        if not task_path.is_absolute():
            task_path = (source_repo or Path.cwd()) / task_path
    task = resolve_task(selected["inference_env"], selected["task_name"], task_path)
    defaults = _merge_known(DEFAULTS, {
        "environment": task.definition["environment"], "reward": task.definition["reward"],
    })
    cfg = _merge_known(_merge_known(defaults, provided), overrides)
    if cfg["rl"]["algorithm"] == "sac" and cfg["rl"]["advantage"] in {None, "gae"}:
        # Switching an existing PPO YAML to SAC does not require removing its
        # legacy selector. GAE is inactive and absent from the SAC contract.
        cfg["rl"]["advantage"] = None
    cfg["environment"]["inference_env"] = resolve_inference_env(cfg["environment"]["inference_env"])
    cfg["environment"]["task_config"] = str(task.config_path)
    validate_config(cfg)
    return cfg


def load_config(path: str | Path, source_repo: Path, overrides: dict | None = None) -> dict:
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        cfg = resolve_config(yaml.safe_load(handle) or {}, overrides, source_repo)
    for section, key in (("policy", "pretrained_path"), ("environment", "deploy_config"),
                         ("training", "output_root")):
        value = cfg[section][key]
        if not value:
            flag = {("policy", "pretrained_path"): "--base-ckpt",
                    ("environment", "deploy_config"): "--deploy-config",
                    ("training", "output_root"): "--output-root"}[section, key]
            raise ValueError(f"{section}.{key} is required; set it in the runtime YAML or pass {flag}")
        resolved = Path(value).expanduser()
        cfg[section][key] = str((source_repo / resolved).resolve() if not resolved.is_absolute() else resolved.resolve())
    cfg["source_repo"] = str(source_repo)
    manifest = cfg["parallel"]["runtime_manifest"]
    if manifest:
        manifest = Path(manifest).expanduser()
        cfg["parallel"]["runtime_manifest"] = str((source_repo / manifest).resolve()
                                                  if not manifest.is_absolute() else manifest.resolve())
    scores = cfg["evaluation"]["score_directory"]
    if scores:
        scores = Path(scores).expanduser()
        cfg["evaluation"]["score_directory"] = str((source_repo / scores).resolve() if not scores.is_absolute() else scores.resolve())
    return cfg


def validate_config(cfg: dict) -> None:
    validate_selection(cfg)
    at_checkpoints = cfg["evaluation"]["at_checkpoints"]
    if type(at_checkpoints) is not bool:
        raise ValueError("evaluation.at_checkpoints must be a boolean")
    if at_checkpoints and (cfg["checkpointing"]["mode"] != "scheduled"
                           or cfg["environment"]["inference_env"] != "sim"
                           or cfg["environment"]["num_envs"] != 4):
        raise ValueError("evaluation.at_checkpoints requires scheduled four-environment simulation")
    schedule = cfg["checkpointing"]
    if schedule["mode"] not in {"legacy", "scheduled"}:
        raise ValueError("checkpointing.mode must be legacy or scheduled")
    for key in ("recovery_every_updates", "keep_recovery", "evaluation_every_updates", "evaluation_checkpoint_count"):
        if type(schedule[key]) is not int or schedule[key] <= 0:
            raise ValueError(f"checkpointing.{key} must be a positive integer")
    if schedule["keep_recovery"] < 2:
        raise ValueError("checkpointing.keep_recovery must retain at least two committed recovery generations")
    if schedule["evaluation_every_updates"] % schedule["recovery_every_updates"]:
        raise ValueError("evaluation_every_updates must be a multiple of recovery_every_updates")
    if schedule["mode"] == "scheduled":
        if cfg["training"]["total_env_steps"] is not None or cfg["training"]["eval_every_updates"] != 0:
            raise ValueError("scheduled mode requires total_env_steps: null and eval_every_updates: 0; use evaluation.at_checkpoints for intermediate native evaluation")
    elif cfg["training"]["total_env_steps"] is None:
        raise ValueError("legacy mode requires a positive total_env_steps")
    scores = cfg["evaluation"]["score_directory"]
    if scores is not None and (not isinstance(scores, str) or not scores.strip()):
        raise ValueError("evaluation.score_directory must be null or a nonempty path")
    for section, keys in {
        "policy": ("freeze_encoder",), "critic": ("freeze_encoder",),
        "ppo": ("normalize_advantage",), "training": ("save_rollouts", "record_rollout_video"),
    }.items():
        for key in keys:
            if type(cfg[section][key]) is not bool:
                raise ValueError(f"{section}.{key} must be a YAML boolean")
    numeric_keys = {
        "policy": ("encoder_lr_scale",),
        "ppo": ("gamma", "gae_lambda", "clip_ratio", "actor_lr", "critic_lr", "max_grad_norm",
                "entropy_coef", "old_kl_coef", "reference_coef", "initial_ratio_tolerance"),
        "environment": ("max_episode_seconds", "init_timeout_seconds", "operation_timeout_seconds",
                        "observation_timeout_seconds", "max_observation_age_seconds", "success_grace_seconds"),
        "reward": ("success", "step_penalty"),
    }
    for section, keys in numeric_keys.items():
        for key in keys:
            value = cfg[section][key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{section}.{key} must be a finite number")
    if not isinstance(cfg["training"]["run_name"], str) or not re.fullmatch(
            r"[A-Za-z0-9_.-]+", cfg["training"]["run_name"]):
        raise ValueError("training.run_name must be one simple directory-name component")
    if cfg["rl"]["algorithm"] not in {"ppo", "sac"}:
        raise ValueError("rl.algorithm must be ppo or sac")
    if type(cfg["rl"]["residual_rl"]) is not bool:
        raise ValueError("rl.residual_rl must be a YAML boolean")
    if cfg["rl"]["algorithm"] == "ppo" and cfg["rl"]["advantage"] != "gae":
        raise ValueError("PPO requires advantage: gae")
    if cfg["rl"]["algorithm"] == "sac" and cfg["rl"]["advantage"] is not None:
        raise ValueError("SAC uses replay and Q targets; set rl.advantage: null or omit it")
    _validate_extensions(cfg)
    env = cfg["environment"]
    get_task_registration(env["inference_env"], env["task_name"])
    if type(env["num_envs"]) is not int or env["num_envs"] not in (1, *PARALLEL_ENV_COUNTS):
        raise ValueError("environment.num_envs must be 1, 2 or 4")
    if cfg["rl"]["algorithm"] == "sac" and env["num_envs"] != 4:
        raise ValueError("Residual SAC requires four parallel simulation environments")
    if env["num_envs"] > 1 and resolve_inference_env(env["inference_env"]) != "sim":
        raise ValueError("The parallel environment backend is simulation-only")
    manifest = cfg["parallel"]["runtime_manifest"]
    if manifest is not None and (not isinstance(manifest, str) or not manifest.strip()):
        raise ValueError("parallel.runtime_manifest must be null or a nonempty path")
    if (env["num_envs"] > 1) != bool(manifest):
        raise ValueError("Parallel environments require an isolated parallel.runtime_manifest; single environment requires null")
    timeout = cfg["parallel"]["worker_timeout_seconds"]
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("parallel.worker_timeout_seconds must be positive and finite")
    positive = [("ppo", k) for k in ("epochs", "minibatch_size", "rollout_min_env_steps",
                 "actor_lr", "critic_lr", "max_grad_norm", "initial_ratio_tolerance")]
    positive += [("environment", k) for k in ("control_hz", "max_episode_steps", "max_episode_seconds",
                 "init_timeout_seconds", "operation_timeout_seconds", "observation_timeout_seconds",
                 "max_observation_age_seconds")]
    positive += [("training", k) for k in ("save_every_updates", "eval_episodes")]
    if cfg["training"]["total_env_steps"] is not None:
        positive.append(("training", "total_env_steps"))
    positive += [("evaluation", "episodes"), ("evaluation", "checkpoint_timeout_seconds")]
    for section, key in positive:
        value = cfg[section][key]
        if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{section}.{key} must be positive and finite")
    integers = {"ppo": ("epochs", "minibatch_size", "rollout_min_env_steps", "critic_warmup_updates"),
                "environment": ("control_hz", "max_episode_steps", "num_envs"),
                "training": ("total_env_steps", "save_every_updates", "eval_every_updates", "eval_episodes", "eval_seed"),
                "evaluation": ("episodes", "seed", "checkpoint_timeout_seconds"), "runtime": ("seed",)}
    for section, keys in integers.items():
        for key in keys:
            if section == "training" and key == "total_env_steps" and cfg[section][key] is None:
                continue
            if type(cfg[section][key]) is not int or cfg[section][key] < 0:
                raise ValueError(f"{section}.{key} must be a nonnegative integer")
    ppo = cfg["ppo"]
    if not 0 < ppo["gamma"] <= 1 or not 0 <= ppo["gae_lambda"] <= 1:
        raise ValueError("gamma must be in (0,1], gae_lambda in [0,1]")
    if not 0 < ppo["clip_ratio"] < 1:
        raise ValueError("clip_ratio must be in (0,1)")
    for key in ("entropy_coef", "old_kl_coef", "reference_coef"):
        if not math.isfinite(ppo[key]) or ppo[key] < 0:
            raise ValueError(f"ppo.{key} must be finite and nonnegative")
    for key in ("value_clip", "target_kl"):
        value = ppo[key]
        if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"ppo.{key} must be null or a positive finite number")
    if ppo["diffusion_logprob_scope"] not in {"executed_chunk", "full_horizon"}:
        raise ValueError("diffusion_logprob_scope must be executed_chunk or full_horizon")
    policy = cfg["policy"]
    if policy["n_action_steps"] is not None and (type(policy["n_action_steps"]) is not int or policy["n_action_steps"] < 1):
        raise ValueError("policy.n_action_steps must be null or a positive integer")
    if not 0 < policy["encoder_lr_scale"] <= 1:
        raise ValueError("encoder_lr_scale must be in (0,1]")
    if not cfg["critic"]["hidden_dims"] or any(type(x) is not int or x <= 0 for x in cfg["critic"]["hidden_dims"]):
        raise ValueError("critic.hidden_dims must contain positive integers")
    for key in ("success", "step_penalty"):
        if not math.isfinite(cfg["reward"][key]):
            raise ValueError(f"reward.{key} must be finite")
    if cfg["reward"]["success"] <= 0 or cfg["reward"]["step_penalty"] < 0:
        raise ValueError("reward.success must be positive and step_penalty nonnegative")
    if not math.isfinite(env["success_grace_seconds"]) or env["success_grace_seconds"] < 0:
        raise ValueError("success_grace_seconds must be finite and nonnegative")
    if env["inference_env"] == "sim":
        ros_names = ("expected_simulator_node", "init_service", "reset_service", "start_service",
                     "success_topic", "stop_topic", "pause_topic")
        for key in ros_names:
            if not isinstance(env[key], str) or not env[key].startswith("/") or len(env[key]) < 2:
                raise ValueError(f"environment.{key} must be an absolute ROS name")
        if len({env[key] for key in ros_names}) != len(ros_names):
            raise ValueError("Task ROS service/topic/node names must be distinct")


def algorithm_gamma(cfg):
    return cfg[cfg["rl"]["algorithm"]]["gamma"]


def _validate_extensions(cfg):
    def number(value, name, *, positive=False):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if positive and value <= 0:
            raise ValueError(f"{name} must be positive")

    def vector(value, name, positive=False):
        values = value if isinstance(value, list) else [value]
        if not values:
            raise ValueError(f"{name} must be nonempty")
        for item in values:
            number(item, name, positive=positive)

    for section, prefix in ((cfg["residual"], "residual"), (cfg["policy"], "policy")):
        start, low, high = (("log_std_init", "log_std_min", "log_std_max") if prefix == "residual"
                            else ("act_log_std_init", "act_log_std_min", "act_log_std_max"))
        for key in (start, low, high):
            number(section[key], f"{prefix}.{key}")
        if not -20 <= section[low] <= section[start] <= section[high] <= 5:
            raise ValueError(f"{prefix}: log std must satisfy -20 <= min <= init <= max <= 5")
    residual = cfg["residual"]
    if not residual["hidden_dims"] or any(type(size) is not int or size <= 0 for size in residual["hidden_dims"]):
        raise ValueError("residual.hidden_dims must contain positive integers")
    vector(residual["scale"], "residual.scale", True)
    if (residual["action_low"] is None) != (residual["action_high"] is None):
        raise ValueError("Residual action bounds must be provided together")
    for key in ("action_low", "action_high"):
        if residual[key] is not None:
            vector(residual[key], f"residual.{key}")
    sac = cfg["sac"]
    for key in ("collect_min_env_steps", "batch_size", "replay_capacity", "learning_starts", "actor_update_interval"):
        if type(sac[key]) is not int or sac[key] <= 0:
            raise ValueError(f"sac.{key} must be a positive integer")
    if sac["learning_starts"] > sac["replay_capacity"]:
        raise ValueError("sac.learning_starts exceeds replay_capacity")
    for key in ("gamma", "updates_per_transition", "actor_lr", "critic_lr", "temperature_lr",
                "initial_temperature", "max_grad_norm", "tau"):
        number(sac[key], f"sac.{key}", positive=True)
    if sac["gamma"] > 1 or sac["tau"] > 1:
        raise ValueError("sac.gamma and sac.tau must be in (0,1]")
    for key in ("backup_entropy", "learn_temperature"):
        if type(sac[key]) is not bool:
            raise ValueError(f"sac.{key} must be a YAML boolean")
    if sac["actor_q_reduction"] not in {"mean", "min"}:
        raise ValueError("sac.actor_q_reduction must be mean or min")
    if sac["target_entropy"] is not None:
        number(sac["target_entropy"], "sac.target_entropy")
    vector(sac["action_scale"], "sac.action_scale", True)
    number(sac["diffusion"]["terminal_std"], "sac.diffusion.terminal_std", positive=True)
    number(sac["diffusion"]["target_entropy"], "sac.diffusion.target_entropy")
    for key in ("gradient_checkpointing", "clip_denoised"):
        if type(sac["diffusion"][key]) is not bool:
            raise ValueError(f"sac.diffusion.{key} must be a YAML boolean")
