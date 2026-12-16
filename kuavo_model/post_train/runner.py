from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch

from .act import ACTActor, ACTValue
from .augmentation import refit_act
from .config import Settings
from .ppo import OnlinePPO, train_online_ppo
from .recording import SuccessBagRecorder, append_json, load_episodes, save_episode
from .rollout import (
    Episode,
    KuavoRollout,
    deploy_config,
    open_rollout,
    recording_profile,
)


def new_run(root: Path, label: str) -> Path:
    directory = (root / f"{label}_{uuid4().hex[:12]}").resolve()
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def load_actor(settings: Settings, source: Path):
    actor = ACTActor(
        source,
        settings.base["device"],
        float(settings.policy["initial_std"]),
    )
    state_path = actor.bundle.parent / "post_train_state.pt"
    state = (
        torch.load(state_path, map_location="cpu", weights_only=True)
        if state_path.is_file()
        else None
    )
    if state is not None:
        if (
            state["log_std"].shape != actor.log_std.shape
            or not torch.isfinite(state["log_std"]).all()
        ):
            raise ValueError(f"Invalid exploration state in {state_path}")
        with torch.no_grad():
            actor.log_std.copy_(state["log_std"])
    return actor, state


def environment_contract(settings: Settings, actor: ACTActor) -> dict:
    contract = {
        "backend": settings.backend,
        "deploy": settings.backend_config["deploy"],
        "exec_steps": actor.exec_steps,
        "max_episode_steps": settings.env["max_episode_steps"],
        "success_reward": settings.env["success_reward"],
        "failure_reward": settings.env["failure_reward"],
    }
    if "max_episode_duration_s" in settings.env:
        contract["max_episode_duration_s"] = settings.env["max_episode_duration_s"]
    return contract


def behavior_context(settings: Settings, actor) -> dict:
    digest = hashlib.sha256()
    for path in sorted(actor.bundle.iterdir()):
        if path.is_file() and path.suffix in {".json", ".safetensors", ".bin"}:
            digest.update(path.name.encode())
            with path.open("rb") as file:
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(block)
    digest.update(actor.log_std.detach().float().cpu().contiguous().numpy().tobytes())
    return {**environment_contract(settings, actor), "policy_id": digest.hexdigest()}


def save_checkpoint(
    directory: Path, actor, learner, counters: dict, settings: Settings
) -> Path:
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(prefix=".checkpoint-", dir=directory.parent) as temp:
        staging = Path(temp) / "checkpoint"
        staging.mkdir()
        actor.export(staging / "pretrained_model")
        torch.save(
            {
                **counters,
                "environment": environment_contract(settings, actor),
                "log_std": actor.log_std.detach().cpu(),
                "learner": learner.state_dict(),
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if actor.log_std.is_cuda
                else None,
            },
            staging / "post_train_state.pt",
        )
        staging.rename(directory)
        pointer = Path(temp) / "last"
        pointer.symlink_to(directory.name, target_is_directory=True)
        pointer.replace(directory.parent / "last")
    actor.bundle = directory / "pretrained_model"
    return directory


def collect(
    settings: Settings,
    actor,
    directory: Path,
    *,
    mode: str,
    episodes: int | None = None,
    start_episode: int = 0,
) -> None:
    context = behavior_context(settings, actor)
    with open_rollout(settings, actor) as rollout:
        if mode == "ppo":
            steps = 0
            for episode in _sample_ppo_episodes(
                settings, rollout, actor, start_episode, episode_limit=episodes
            ):
                save_episode(directory / "ppo_rollouts", episode, context)
                steps += episode.executed_steps
                print(
                    f"Rollout {episode.outcome}: {steps} control steps collected",
                    flush=True,
                )
            return

        if episodes is None or episodes < 1:
            raise ValueError("ACT collection requires a positive episode count")
        with SuccessBagRecorder(
            directory,
            rollout.profile,
            settings.backend_config.get("bag_topic_aliases", {}),
            {"backend": settings.backend, "policy_id": context["policy_id"]},
        ) as recorder:
            for attempt in range(episodes):
                episode = rollout.run_episode(actor, settings.seed + attempt, recorder)
                if episode is None:
                    if rollout.backend.stopped or rollout.backend.ros.is_shutdown():
                        break
                    continue
                print(
                    f"Rollout {attempt + 1}/{episodes}: {episode.outcome}", flush=True
                )
    if not any((directory / "success_bags").glob("*.bag")):
        raise RuntimeError(
            f"No valid success bags were recorded. See {directory / 'episodes.jsonl'}"
        )


def _sample_ppo_episodes(
    settings: Settings,
    rollout: KuavoRollout,
    actor,
    start_episode: int,
    *,
    episode_limit: int | None = None,
) -> Iterator[Episode]:
    min_steps = settings.policy["min_steps_per_update"]
    steps = 0
    # A completed PPO episode contributes at least one control step.
    for index in range(min_steps if episode_limit is None else episode_limit):
        seed = settings.seed + start_episode + index
        episode = rollout.run_episode(actor, seed)
        if episode is None or not episode.executed_steps:
            raise RuntimeError(
                "Rollout aborted or produced no valid control steps"
            )
        steps += episode.executed_steps
        yield episode
        if episode_limit is None and steps >= min_steps:
            break


def train(
    settings: Settings, source: Path, rollouts: Path | None, resume: bool
) -> Path:
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    actor, state = load_actor(settings, source)
    learner = OnlinePPO(actor, ACTValue(actor), settings.policy)
    counters = {"updates": 0, "actor_updates": 0, "consumed_episodes": []}
    if resume:
        if state is None:
            raise ValueError(
                "--resume requires a post_train checkpoint directory with training state"
            )
        if state["environment"] != environment_contract(settings, actor):
            raise ValueError("PPO resume requires the original environment contract")
        counters = {key: state[key] for key in counters}
        learner.load_state_dict(state["learner"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if actor.log_std.is_cuda and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    augmentation = settings.data_augmentation
    trigger = augmentation["after_actor_updates"] if augmentation["enabled"] else None
    remaining = settings.policy["updates"] - counters["updates"]
    count = min(remaining, 1) if rollouts else remaining
    if count < 1:
        raise ValueError("The configured update budget has already been reached")
    if rollouts:
        recorded = sorted(rollouts.glob("*.pt")) if rollouts.is_dir() else [rollouts]
        if not recorded:
            raise ValueError(f"No PPO rollout files in {rollouts}")
        episodes = load_episodes(recorded, behavior_context(settings, actor))
    min_steps = settings.policy["min_steps_per_update"]
    save_interval = settings.policy["checkpoint_every_updates"]
    run = new_run(settings.output_root, "act_ppo")
    output = None
    with nullcontext() if rollouts else open_rollout(settings, actor) as env:
        for index in range(count):
            if not rollouts:
                episodes = list(
                    _sample_ppo_episodes(
                        settings, env, actor, len(counters["consumed_episodes"])
                    )
                )
            executed_steps = sum(episode.executed_steps for episode in episodes)
            if executed_steps < min_steps:
                raise ValueError(
                    f"PPO batch has {executed_steps} control steps; "
                    f"at least {min_steps} are required"
                )
            ids = [episode.episode_id for episode in episodes]
            if set(ids).intersection(counters["consumed_episodes"]):
                raise ValueError(
                    "This checkpoint has already consumed at least one rollout in the batch"
                )
            metrics = train_online_ppo(learner, episodes)
            counters["updates"] += 1
            counters["actor_updates"] += int(metrics["actor_steps"] > 0)
            counters["consumed_episodes"].extend(ids)
            updates = counters["updates"]
            evaluation_checkpoint = updates % save_interval == 0
            augmentation_due = (
                trigger is not None and counters["actor_updates"] >= trigger
            )
            checkpoint = None
            if evaluation_checkpoint or index == count - 1 or augmentation_due:
                checkpoint = save_checkpoint(
                    run / "checkpoints" / f"update_{updates:06d}",
                    actor,
                    learner,
                    counters,
                    settings,
                )
                output = checkpoint
            metrics.update(
                updates=updates,
                actor_updates=counters["actor_updates"],
                executed_steps=executed_steps,
                checkpoint=str(checkpoint) if checkpoint else None,
                evaluation_checkpoint=evaluation_checkpoint,
            )
            append_json(run / "updates.jsonl", metrics)
            print(json.dumps(metrics, ensure_ascii=False), flush=True)
            if augmentation_due:
                break

    if trigger is not None and counters["actor_updates"] >= trigger:
        directory = new_run(Path(augmentation["output_root"]), "sim_successes")
        collect(
            settings,
            actor,
            directory,
            episodes=augmentation["rollout_episodes"],
            mode="act",
        )
        profile = json.loads((directory / "profile.json").read_text(encoding="utf-8"))
        output = refit_act(
            settings,
            actor.bundle,
            directory / "success_bags",
            Path(augmentation["expert_dataset"]).expanduser().resolve(),
            directory / "refit",
            profile,
        )
    return output


def refit(
    settings: Settings, source: Path, bag_dir: Path, expert_dataset: Path
) -> Path:
    actor, _ = load_actor(settings, source)
    profile_file = bag_dir.parent / "profile.json"
    if profile_file.is_file():
        profile = json.loads(profile_file.read_text(encoding="utf-8"))
    else:
        profile = recording_profile(
            deploy_config(settings), actor, settings.data_augmentation["sample_drop"]
        )
    parent = new_run(settings.output_root, "act_refit")
    return refit_act(
        settings, actor.bundle, bag_dir, expert_dataset, parent / "refit", profile
    )
