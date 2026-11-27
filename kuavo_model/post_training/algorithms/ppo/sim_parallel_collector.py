"""Simulation-only parallel collector; PPO buffers and GAE remain backend-neutral."""

from pathlib import Path
import logging

import torch

from .parallel_buffer import ParallelRolloutBuffer
from ...checkpoints.loader import checkpoint_update_index
from ...common.optimization import restore_rng, rng_state, seed_everything
from ...common.transitions import Transition
from ...tasks.registry import require_simulation


def _collect(workspace, pool, *, evaluation_episodes=None):
    cfg, adapter = workspace.cfg, workspace.adapter
    require_simulation(cfg["environment"], "Parallel simulation collection")
    training = evaluation_episodes is None
    phase = "train" if training else "evaluation"
    minimum = cfg["ppo"]["rollout_min_env_steps"]
    if training and cfg["training"]["total_env_steps"] is not None:
        minimum = min(minimum, cfg["training"]["total_env_steps"] - workspace.total_env_steps)
    buffer = ParallelRolloutBuffer(workspace.update_index, pool.num_envs)
    original_processors = adapter.processors
    processors = [original_processors.fork() for _ in range(pool.num_envs)]
    states = {}
    outcomes = []
    collected = started = 0
    first_episode = workspace.total_episodes if training else 0
    adapter.reset_episode()

    def start(index):
        nonlocal started
        if (training and collected >= minimum) or (not training and started >= evaluation_episodes):
            return
        started += 1
        episode = first_episode + started
        states[index] = {"episode": episode, "steps": 0, "return": 0.0, "clipped": 0,
                         "episode_start": len(buffer.buffers[index]), "result": None}
        directory = None
        if cfg["training"].get("record_rollout_video", False):
            directory = str(Path(workspace.run_dir) / "rollout_videos" / phase / f"env_{index:03d}"
                            / f"policy_{workspace.update_index:06d}" / f"episode_{episode:06d}")
        pool.submit(index, "reset", {"video_directory": directory, "video_metadata": {
            "phase": phase, "episode": episode, "env_id": index, "policy_version": workspace.update_index,
            "policy_version_scope": "current_workspace_update_counter",
            "source_checkpoint": str(adapter.checkpoint),
            "source_checkpoint_update_index": checkpoint_update_index(adapter.checkpoint),
        }})

    def send_actions(index, observation):
        adapter.processors = processors[index]
        with torch.no_grad():
            sample = adapter.sample_for_rollout(observation, deterministic=not training,
                                                policy_version=workspace.update_index)
            value = float(workspace.critic(observation)[0]) if training else 0.0
        states[index].update(observation=observation, sample=sample, value=value)
        pool.submit(index, "step", sample.env_actions.detach().cpu().numpy())

    try:
        for index in range(pool.num_envs):
            start(index)
        while pool.pending:
            index, command, result = pool.receive()
            state = states[index]
            if command == "reset":
                processors[index].reset()
                send_actions(index, result)
            elif command == "step":
                adapter.processors = processors[index]
                next_value = 0.0
                if training and not result.terminated:
                    with torch.no_grad():
                        next_value = float(workspace.critic(result.observation)[0])
                if training:
                    own = buffer.buffers[index]
                    if result.steps_executed == 0:
                        own.merge_late_boundary(result, cfg["ppo"]["gamma"], state["episode_start"], next_value)
                    else:
                        result.info["env_id"] = index
                        own.append(Transition(state["observation"], state["sample"], result.reward,
                                              state["value"], next_value, result.terminated, result.truncated,
                                              result.steps_executed, info=result.info))
                        workspace.total_env_steps += result.steps_executed
                        workspace.total_decisions += 1
                collected += result.steps_executed
                state["steps"] += result.steps_executed
                state["return"] += sum(result.info["reward_terms"].values())
                state["clipped"] += result.info.get("clipped_action_dimensions", 0)
                state["result"] = result
                workspace.last_observation = result.observation
                if result.terminated or result.truncated:
                    pool.submit(index, "finish")
                else:
                    send_actions(index, result.observation)
            elif command == "finish":
                if result is not None:
                    workspace.logger.record("rollout_video", **result)
                    if not result["complete"]:
                        logging.getLogger("post_training").warning("Incomplete rollout video: %s", result)
                final = state["result"]
                row = {"phase": phase, "env_id": index, "episode": state["episode"],
                       "policy_version": workspace.update_index, "success": bool(final.info["success"]),
                       "stop_reason": final.info["stop_reason"], "episode_return": state["return"],
                       "physical_steps": state["steps"], "clipped_action_dimensions": state["clipped"],
                       "total_env_steps": workspace.total_env_steps}
                workspace.logger.record("episode", **row)
                outcomes.append(row)
                if training:
                    workspace.total_episodes += 1
                start(index)
            else:
                raise RuntimeError(f"Unexpected parallel collector response: {command}")
        workspace.logger.record("parallel_collection", policy_version=workspace.update_index,
                                num_envs=pool.num_envs, physical_steps=collected,
                                global_minimum_env_steps=minimum if training else None,
                                completed_episodes=len(outcomes), transitions=len(buffer))
        return buffer, outcomes
    except BaseException as error:
        workspace.logger.record("invalid_episode", phase="collection" if training else "evaluation",
                                error=repr(error), discarded_rollout_transitions=len(buffer))
        raise
    finally:
        adapter.processors = original_processors
        adapter.reset_episode()


def collect_parallel(workspace, pool):
    return _collect(workspace, pool)[0]


def evaluate_parallel(workspace, pool, episodes, seed):
    snapshot = rng_state()
    try:
        seed_everything(seed)
        _, rows = _collect(workspace, pool, evaluation_episodes=episodes)
        if len(rows) != episodes:
            raise RuntimeError("Parallel evaluation did not complete the requested episode count")
        summary = {"episodes": episodes, "successes": sum(row["success"] for row in rows),
                   "success_rate": sum(row["success"] for row in rows) / episodes,
                   "mean_return": sum(row["episode_return"] for row in rows) / episodes,
                   "mean_physical_steps": sum(row["physical_steps"] for row in rows) / episodes,
                   "policy_rng_seed": seed, "simulator_seed_controlled": False,
                   "inference_env": "sim", "task_name": workspace.cfg["environment"]["task_name"],
                   "num_envs": pool.num_envs, "worker_identities": pool.identities,
                   "policy_mode": "native DDPM"}
        workspace.logger.record("evaluation", update_index=workspace.update_index, **summary)
        return summary
    finally:
        restore_rng(snapshot)
