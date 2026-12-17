from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import yaml

from .backends import Outcome, RealBackend, SimBackend
from .config import Settings
from .kuavo_env import make_post_train_env


@dataclass
class Transition:
    observation: dict
    actions: object
    old_logprob: float
    rewards: list[float]


@dataclass
class SACTransition:
    observation: dict
    actions: object
    rewards: list[float]


@dataclass
class Episode:
    episode_id: str
    outcome: str
    transitions: list[Transition | SACTransition]
    final_observation: dict

    @property
    def executed_steps(self) -> int:
        return sum(len(transition.rewards) for transition in self.transitions)


class KuavoRollout:
    def __init__(self, env, backend, settings: Settings, profile: dict):
        self.env = env
        self.backend = backend
        self.profile = profile
        self.limit = settings.env["max_episode_steps"]
        self.duration_s = settings.env.get("max_episode_duration_s")
        self.success_reward = settings.env["success_reward"]
        self.failure_reward = settings.env["failure_reward"]
        self.steps = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.env.close()
        finally:
            self.backend.close()

    def execute(self, actions, observation, deadline: float | None = None):
        rewards = []
        outcome = None
        for action in actions:
            outcome = self.backend.poll(deadline)
            if outcome:
                break
            observation, _, terminated, truncated, _ = self.env.step(action)
            rewards.append(0.0)
            self.steps += 1
            outcome = self.backend.poll(deadline)
            if outcome:
                break
            if terminated:
                outcome = Outcome("failure", "underlying environment terminated")
                break
            if truncated or self.steps >= self.limit:
                outcome = Outcome("timeout", "episode step limit")
                break
        return observation, rewards, outcome

    def run_episode(
        self, actor, seed: int, recorder=None, *, mode: str = "ppo"
    ) -> Episode | None:
        if mode not in {"ppo", "sac", "act"}:
            raise ValueError(f"Unknown rollout mode {mode}")
        deterministic = recorder is not None or mode == "act"
        episode_id = uuid4().hex
        outcome = Outcome("abort", "incomplete episode")
        transitions = []
        self.steps = 0
        try:
            if event := self.backend.prepare(episode_id):
                outcome = event
                return None
            raw, _ = self.env.reset(seed=seed)
            actor.reset_episode()
            observation = actor.snapshot(raw)
            if recorder is not None:
                recorder.start(episode_id)
            self.backend.start()
            deadline = (
                time.monotonic() + self.duration_s
                if self.duration_s is not None
                else None
            )
            while True:
                if event := self.backend.poll(deadline):
                    outcome = event
                    break
                if deterministic:
                    actions = actor.deterministic_action(observation)
                elif mode == "sac":
                    actions, sampled = actor.sample(observation)
                else:
                    actions, sampled, old = actor.sample(observation)
                expected_shape = (actor.exec_steps, actor.action_dim)
                if actions.shape != expected_shape or not np.isfinite(actions).all():
                    raise ValueError(
                        f"Invalid physical action block, expected {expected_shape}"
                    )
                raw, rewards, event = self.execute(actions, raw, deadline)
                if rewards:
                    if not deterministic:
                        if mode == "sac":
                            transitions.append(
                                SACTransition(observation, sampled, rewards)
                            )
                        else:
                            transitions.append(
                                Transition(
                                    observation,
                                    sampled,
                                    float(old[: len(rewards)].sum()),
                                    rewards,
                                )
                            )
                    observation = actor.snapshot(raw)
                if event:
                    outcome = event
                    break
            if outcome.kind == "abort" or not self.steps:
                if not self.steps and outcome.kind == "success":
                    outcome = Outcome("abort", "success arrived before an action")
                return None
            if transitions and outcome.terminated:
                transitions[-1].rewards[-1] += (
                    self.success_reward
                    if outcome.kind == "success"
                    else self.failure_reward
                )
            return Episode(episode_id, outcome.kind, transitions, observation)
        finally:
            try:
                if recorder is not None:
                    recorder.finish(outcome, self.steps)
            finally:
                self.backend.finish()


def deploy_config(settings: Settings):
    from kuavo_deploy.config import load_kuavo_config

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "post_train.yaml"
        with path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(
                {
                    "env": {
                        **settings.backend_config["deploy"],
                        "inference_env": settings.backend,
                    },
                    "inference": {"policy_type": "act"},
                },
                file,
            )
        cfg = load_kuavo_config(str(path))
    if not cfg.env.only_arm or cfg.env.control_mode != "joint":
        raise ValueError("Kuavo ACT post_train requires joint-space arm control")
    return cfg


def recording_profile(cfg, actor, sample_drop: int) -> dict:
    cameras = cfg.env.obs_key_map
    if "head_cam_h" not in cameras:
        raise ValueError("The standard Kuavo bag converter requires a head camera")
    return {
        "platform_type": cfg.env.platform_type,
        "eef_type": cfg.env.eef_type,
        "which_arm": cfg.env.which_arm,
        "is_binary": cfg.env.is_binary,
        "train_hz": cfg.env.ros_rate,
        "main_timeline": "head_cam_h",
        "main_timeline_fps": cameras["head_cam_h"]["frequency"],
        "sample_drop": sample_drop,
        "use_depth": any("depth" in key for key in actor.native.config.input_features),
        "resize": dict(zip(("width", "height"), cfg.env.image_size, strict=True)),
    }


def validate_act_environment(cfg, actor) -> None:
    expected_dim = 16 if cfg.env.which_arm == "both" else 8
    if actor.action_dim != expected_dim:
        raise ValueError(
            f"{cfg.env.which_arm} arm control requires {expected_dim} ACT actions"
        )
    camera_shapes = {}
    for key, info in cfg.env.obs_key_map.items():
        if "cam" in key or "depth" in key:
            width, height = info["handle"]["params"]["resize_wh"]
            if "depth" in key:
                camera_shapes[f"observation.{key}"] = (1, height, width)
            else:
                camera_shapes[f"observation.images.{key}"] = (3, height, width)
    if {"joint_q", "gripper"} <= cfg.env.obs_key_map.keys():
        camera_shapes["observation.state"] = (expected_dim,)
    for key, feature in actor.native.config.input_features.items():
        shape = camera_shapes.get(key)
        if shape != tuple(feature.shape):
            raise ValueError(
                f"Checkpoint input {key} has shape {feature.shape}, Kuavo provides {shape}"
            )


def joint_action_bounds(cfg) -> tuple[np.ndarray, np.ndarray]:
    """Kuavo joint commands place each gripper after its seven arm joints."""
    limits = cfg.env.limits
    arm_indices = {"left": (0,), "right": (1,), "both": (0, 1)}
    low, high = (
        np.asarray(
            [
                value
                for arm in arm_indices[cfg.env.which_arm]
                for value in (
                    *limits["joint_q"][side][7 * arm : 7 * (arm + 1)],
                    limits["gripper"][side][arm],
                )
            ],
            dtype=np.float64,
        )
        for side in ("min", "max")
    )
    if not np.isfinite([low, high]).all() or np.any(low >= high):
        raise ValueError("SAC requires finite, strictly ordered Kuavo action bounds")
    return low, high


def open_rollout(settings: Settings, actor) -> KuavoRollout:
    import rospy

    cfg = deploy_config(settings)
    validate_act_environment(cfg, actor)
    if not rospy.core.is_initialized():
        rospy.init_node("kuavo_post_train", anonymous=True)
    timeout = settings.env["ready_timeout_s"]
    if settings.backend == "sim":
        backend = SimBackend(timeout)
    else:
        backend = RealBackend(
            timeout,
            settings.backend_config["episode_topic"],
            settings.backend_config["event_topic"],
        )
    env = None
    try:
        env = make_post_train_env(cfg, settings.env["max_episode_steps"])
        if env.action_space.shape != (actor.action_dim,):
            raise ValueError(
                f"ACT action size {actor.action_dim} disagrees with {env.action_space}"
            )
        if settings.algorithm == "sac":
            low, high = actor.action_bounds
            if not np.array_equal(low, env.action_space.low) or not np.array_equal(
                high, env.action_space.high
            ):
                raise ValueError(
                    "SAC action bounds disagree with the Kuavo environment"
                )
        profile = recording_profile(
            cfg, actor, settings.data_augmentation["sample_drop"]
        )
        return KuavoRollout(env, backend, settings, profile)
    except BaseException:
        try:
            if env is not None:
                env.close()
        finally:
            backend.close()
        raise
