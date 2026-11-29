"""SAC collection over the existing isolated ROS worker protocol, without GAE."""

from pathlib import Path
import time

import torch

from .transitions import SACCollection, SACTransition
from ...checkpoints.loader import checkpoint_update_index
from ...tasks.registry import require_simulation


def collect(workspace, pool):
    collection_started = time.monotonic()
    cfg, adapter = workspace.cfg, workspace.adapter
    require_simulation(cfg["environment"], "Parallel SAC simulation collection")
    collection = SACCollection(workspace.update_index)
    minimum = cfg["sac"]["collect_min_env_steps"]
    if cfg["training"]["total_env_steps"] is not None:
        minimum = min(minimum, cfg["training"]["total_env_steps"] - workspace.total_env_steps)
    original = adapter.processors
    processors = [original.fork() for _ in range(pool.num_envs)]
    states = {}
    started = physical_steps = 0
    first_episode = workspace.total_episodes

    def start(index):
        nonlocal started
        if physical_steps >= minimum:
            return
        started += 1
        episode = first_episode + started
        states[index] = {"episode": episode, "transitions": [], "steps": 0, "result": None}
        video = None
        if cfg["training"]["record_rollout_video"]:
            video = str(
                Path(workspace.run_dir)
                / "rollout_videos/train"
                / f"env_{index:03d}"
                / f"policy_{workspace.update_index:06d}"
                / f"episode_{episode:06d}"
            )
        pool.submit(
            index,
            "reset",
            {
                "video_directory": video,
                "video_metadata": {
                    "phase": "train",
                    "env_id": index,
                    "episode": episode,
                    "policy_version": workspace.update_index,
                    "policy_version_scope": "current_workspace_update_counter",
                    "algorithm": "sac",
                    "residual_rl": cfg["rl"]["residual_rl"],
                    "entropy_kind": adapter.entropy_kind,
                    "source_checkpoint": str(adapter.checkpoint),
                    "source_checkpoint_update_index": checkpoint_update_index(adapter.checkpoint),
                },
            },
        )

    def send(index, observation, context=None):
        adapter.processors = processors[index]
        with torch.no_grad():
            context = adapter.prepare_context(observation) if context is None else context
            sample = adapter.sample_for_rollout(
                observation, policy_version=workspace.update_index, context=context
            )
        states[index].update(observation=observation, context=context, sample=sample)
        pool.submit(index, "step", sample.env_actions.detach().cpu().numpy())

    try:
        adapter.reset_episode()
        for index in range(pool.num_envs):
            start(index)
        while pool.pending:
            index, command, result = pool.receive()
            state = states[index]
            adapter.processors = processors[index]
            if command == "reset":
                processors[index].reset()
                send(index, result)
            elif command == "step":
                with torch.no_grad():
                    next_context = adapter.prepare_context(result.observation)
                if result.steps_executed:
                    state["transitions"].append(
                        SACTransition(
                            state["observation"],
                            result.observation,
                            state["sample"].model_actions,
                            result.reward,
                            result.terminated,
                            result.truncated,
                            result.steps_executed,
                            state["context"],
                            next_context,
                            result.info,
                        )
                    )
                    physical_steps += result.steps_executed
                    state["steps"] += result.steps_executed
                    workspace.total_env_steps += result.steps_executed
                    workspace.total_decisions += 1
                else:
                    if not state["transitions"]:
                        raise RuntimeError("Zero-step terminal has no preceding SAC transition")
                    previous = state["transitions"][-1]
                    previous.reward += (
                        cfg["sac"]["gamma"] ** previous.steps_executed * result.reward
                    )
                    previous.terminated, previous.truncated = result.terminated, result.truncated
                    previous.next_observation, previous.next_context = (
                        result.observation,
                        next_context,
                    )
                state["result"] = result
                workspace.last_observation = result.observation
                if result.terminated or result.truncated:
                    pool.submit(index, "finish")
                else:
                    send(index, result.observation, next_context)
            elif command == "finish":
                # Only completed, healthy episodes enter this staged collection.
                for transition in state["transitions"]:
                    collection.append(transition)
                workspace.total_episodes += 1
                final = state["result"]
                workspace.logger.record(
                    "episode",
                    phase="train",
                    env_id=index,
                    episode=state["episode"],
                    policy_version=workspace.update_index,
                    success=bool(final.info["success"]),
                    physical_steps=state["steps"],
                    stop_reason=final.info["stop_reason"],
                    total_env_steps=workspace.total_env_steps,
                )
                if result is not None:
                    workspace.logger.record("rollout_video", **result)
                start(index)
            else:
                raise RuntimeError(f"Unexpected SAC worker reply: {command}")
        elapsed = max(time.monotonic() - collection_started, 1e-9)
        workspace.logger.record(
            "parallel_collection",
            algorithm="sac",
            policy_version=workspace.update_index,
            num_envs=pool.num_envs,
            physical_steps=physical_steps,
            transitions=len(collection),
            global_minimum_env_steps=minimum,
            collection_seconds=elapsed,
            physical_steps_per_second=physical_steps / elapsed,
        )
        return collection
    except BaseException as error:
        workspace.logger.record(
            "invalid_episode",
            phase="collection",
            error=repr(error),
            discarded_rollout_transitions=sum(
                len(state["transitions"]) for state in states.values()
            ),
        )
        raise
    finally:
        adapter.processors = original
        adapter.reset_episode()
