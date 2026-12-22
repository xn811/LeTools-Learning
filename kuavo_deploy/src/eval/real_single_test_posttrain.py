"""Record transitions at the native ACT control boundary."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from kuavo_data.posttrain.recording import as_numpy, clock, snapshot, vector


class PolicyHistory:
    """Observe the native select_action call without predicting another chunk."""

    def __init__(self, policy):
        self.ensemble = policy.config.temporal_ensemble_coeff is not None
        self.plan_id = -1
        self.offset = 0
        self.plan = None
        predict = policy.predict_action_chunk

        def capture(batch):
            result = predict(batch)
            self.plan = as_numpy(result)[0].copy()
            if not np.isfinite(self.plan).all():
                raise ValueError("Native ACT generated a non-finite plan")
            self.plan_id += 1
            self.offset = 0
            return result

        policy.predict_action_chunk = capture

    def before_action(self, policy):
        self.plan = None
        if not self.ensemble:
            return {}
        state = policy.temporal_ensembler
        if state.ensembled_actions is None:
            return {}
        return {
            "ensemble_actions_before": as_numpy(state.ensembled_actions)[0].copy(),
            "ensemble_counts_before": as_numpy(state.ensembled_actions_count).copy(),
        }


def capture_rollout(config, env, recorder, exploration, noise_seed, control, record):
    import torch

    from kuavo_data.posttrain.dataset import bundle_fingerprints
    from kuavo_deploy.utils.policy_loader import inject_task_prompt
    from kuavo_deploy.utils.policy_loader_posttrain import (
        load_native_policy_bundle,
        mask_spec,
    )

    cfg = config.inference
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    recorder.stage = "load_policy"
    policy, preprocessor, postprocessor, directory = load_native_policy_bundle(
        Path(cfg.pretrained_path), torch.device(cfg.device)
    )
    policy.reset()
    history = PolicyHistory(policy) if record else None
    shapes = {key: tuple(feature.shape) for key, feature in policy.config.input_features.items()}
    hand_targets = None
    send_hand = env.send_qiangnao_positions

    def capture_hand(positions):
        nonlocal hand_targets
        sent = send_hand(positions)
        hand_targets = vector(sent, 12).copy()
        return sent

    env.send_qiangnao_positions = capture_hand
    metadata = (
        {
            "checkpoint": str(directory),
            "checkpoint_files_sha256": bundle_fingerprints(Path(directory)),
            "input_shapes": shapes,
            "action_layout": ["left_arm_7_rad", "left_grip_0to1", "right_arm_7_rad", "right_grip_0to1"],
            "n_action_steps": policy.config.n_action_steps,
            "chunk_size": policy.config.chunk_size,
            "temporal_ensemble_coeff": policy.config.temporal_ensemble_coeff,
            "mask": mask_spec(directory),
            "ros_rate": env.ros_rate,
            "task_prompt": cfg.task_prompt,
            "deploy": asdict(config),
            "policy_seed": cfg.seed,
            "reset_seed": cfg.start_seed,
            "exploration_seed": noise_seed,
            "exploration_mode": "ar1" if exploration.std.any() else "zero_noise",
            "exploration_ar1_rho": exploration.rho,
            "exploration_std": exploration.std.tolist(),
            "exploration_abs_limit": exploration.limit.tolist(),
        }
        if record
        else {}
    )
    reason = control()
    if reason:
        return reason
    recorder.stage = "reset"
    raw, _ = env.reset(seed=cfg.start_seed)
    metadata["initial_observation_sampled"] = clock()
    if record:
        recorder.begin(snapshot(raw, shapes), metadata)
    obs = preprocessor(inject_task_prompt(raw, cfg.task_prompt))

    for step in range(cfg.max_episode_steps):
        recorder.stage = "inference"
        reason = control()
        if reason:
            return reason
        arrays = history.before_action(policy) if record else {}
        inference_started = clock()
        with torch.inference_mode():
            action = policy.select_action(obs)
        mean = vector(as_numpy(postprocessor(action).squeeze(0)), 16).copy()
        request, sample = exploration.request(
            mean,
            env.action_space.low,
            env.action_space.high,
            record=arrays,
        )
        reason = control()
        if reason:
            return reason
        hand_targets = None
        command_started = clock()
        recorder.pending_command = {"index": step, "requested": request.tolist(), "started": command_started}
        recorder.stage = "env_step"

        raw, reward, terminated, truncated, info = env.step(request.copy())
        observed = clock()
        recorder.stage = "record_step"
        if env.episode_steps != step + 1 or hand_targets is None:
            raise RuntimeError("Deployment did not confirm a complete arm and hand command step")
        sent_arm = vector(env.last_safety_sent_arm_command, 14)
        sent = np.r_[sent_arm[:7], hand_targets[0] / 100, sent_arm[7:], hand_targets[6] / 100]

        arrays.update(
            action_mean=mean,
            action_noise=sample,
            action_requested=request,
            action_sent=sent,
            hand_targets_sent=hand_targets,
        )
        if record and history.plan is not None:
            arrays["act_plan_normalized"] = history.plan
        if record:
            recorder.step(
                snapshot(raw, shapes),
                arrays,
                {
                    "act_plan_id": history.plan_id,
                    "step_in_act_plan": history.offset,
                    "grasp_phase": int(info.get("grasp_phase", -1)),
                    "native_reward": float(reward),
                    "env_terminated": bool(terminated),
                    "env_truncated": bool(truncated),
                    "inference_started": inference_started,
                    "command_started": command_started,
                    "next_observation_sampled": observed,
                },
            )
        if record:
            history.offset += 1
        if terminated or truncated:
            return "env_terminated" if terminated else "max_steps"
        obs = preprocessor(inject_task_prompt(raw, cfg.task_prompt))
    return "max_steps"


def classify_error(exc, stage):
    message = str(exc).lower()
    if any(
        fragment in message
        for fragment in (
            "safety check failed",
            "safetysupervisor",
            "startup rejected",
            "final arm command rejected",
            "arm ramp tracking failed",
            "exceeds configured joint limits",
            "arm ramp command was not sent",
            "arm command was not sent",
            "qiangnao command was not sent",
        )
    ):
        return "safety_stop"
    if "interrupted" in message and stage == "env_step":
        return "interrupted_in_flight"
    return "capture_error" if stage == "record_step" else "deployment_error"
