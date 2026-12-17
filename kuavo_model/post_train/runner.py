from __future__ import annotations

import fcntl
import hashlib
import json
import os
import random
import re
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from shutil import rmtree
from statistics import fmean
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch

from . import replay
from .augmentation import refit_act
from .config import Settings
from .ppo import ACTActor, ACTValue, OnlinePPO
from .recording import SuccessBagRecorder, append_json, load_episodes, save_episode
from .rollout import (
    Episode,
    KuavoRollout,
    deploy_config,
    joint_action_bounds,
    open_rollout,
    recording_profile,
    validate_act_environment,
)
from .sac import OnlineSAC, SACActor


def new_run(root: Path, label: str) -> Path:
    directory = (root / f"{label}_{uuid4().hex[:12]}").resolve()
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def load_actor(settings: Settings, source: Path, deploy=None):
    device = settings.base["device"]
    initial_std = float(settings.policy["initial_std"])
    if settings.algorithm == "sac":
        deploy = deploy if deploy is not None else deploy_config(settings)
        actor = SACActor(source, device, initial_std, joint_action_bounds(deploy))
        validate_act_environment(deploy, actor)
    else:
        actor = ACTActor(source, device, initial_std)
    state_path = actor.bundle.parent / actor.state_file
    state = (
        torch.load(
            state_path,
            map_location="cpu",
            weights_only=True,
            mmap=settings.algorithm == "sac",
        )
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
    if actor.ensemble_shape[0]:
        config = actor.native.config
        contract["temporal_ensemble"] = {
            "coefficient": config.temporal_ensemble_coeff,
            "chunk_size": config.chunk_size,
        }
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


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_json(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def _file_signature(path: Path, *, sync: bool = False) -> dict:
    with path.open("rb+" if sync else "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        if sync:
            os.fsync(file.fileno())
        return {"sha256": digest, "size": os.fstat(file.fileno()).st_size}


def _publish_pointer(root: Path, name: str, directory: Path) -> None:
    pointer = root / f".{name}-{uuid4().hex}"
    try:
        pointer.symlink_to(directory.relative_to(root), target_is_directory=True)
        pointer.replace(root / name)
        _sync_directory(root)
    finally:
        pointer.unlink(missing_ok=True)


def _checkpoint_files(directory: Path, state_file: str) -> list[Path]:
    model = directory / "pretrained_model"
    required = ("config.json", "model.safetensors")
    if any(not (model / name).is_file() for name in required):
        raise ValueError(f"Incomplete native ACT export in {model}")
    return [
        directory / state_file,
        *sorted(path for path in model.iterdir() if path.is_file()),
    ]


def save_checkpoint(
    root, actor, learner, counters, contract, metrics, previous, evaluation_seeds
):
    recoveries = root / "recovery"
    if not recoveries.is_dir():
        recoveries.mkdir(parents=True)
        _sync_directory(root)
        _sync_directory(root.parent)
    identity = uuid4().hex
    directory = recoveries / f"update_{counters['updates']:06d}_{identity}"
    with TemporaryDirectory(prefix=".staging-", dir=recoveries) as temp:
        staging = Path(temp) / "checkpoint"
        staging.mkdir()
        actor.export(staging / "pretrained_model")
        learner_state = learner.checkpoint_state(staging)
        torch.save(
            {
                **counters,
                "environment": contract,
                **learner_state,
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if actor.log_std.is_cuda
                else None,
            },
            staging / actor.state_file,
        )
        manifest = {
            "version": 1,
            "id": identity,
            "updates": counters["updates"],
            "state_file": actor.state_file,
            "metrics": metrics,
            "evaluation_seeds": evaluation_seeds,
            "files": {
                str(path.relative_to(staging)): _file_signature(path, sync=True)
                for path in _checkpoint_files(staging, actor.state_file)
            },
        }
        if replay_index := learner_state.get("replay"):
            replay_dir = staging / "replay"
            manifest["replay_files"] = {
                path.name: path.stat().st_size for path in replay_dir.glob("*.pt")
            }
            expected = {
                f"{entry['episode_id']}.pt" for entry in replay_index["entries"]
            }
            if set(manifest["replay_files"]) != expected:
                raise ValueError("Incomplete SAC checkpoint replay snapshot")
            _sync_directory(replay_dir)
        _sync_directory(staging / "pretrained_model")
        _write_json(staging / "COMMIT.json", manifest)
        _sync_directory(staging)
        staging.rename(directory)
        _sync_directory(recoveries)

    if previous is not None:
        _publish_pointer(root, "previous", previous)
    _publish_pointer(root, "last", directory)
    for older in _recovery_directories(root):
        if older not in (directory, previous):
            rmtree(older)
    _sync_directory(recoveries)
    actor.bundle = directory / "pretrained_model"
    return directory, manifest


def _recovery_directories(root: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in (root / "recovery").glob("update_*_*")
            if path.is_dir()
            and not path.is_symlink()
            and re.fullmatch(r"update_[0-9]{6,}_[0-9a-f]{32}", path.name)
        ),
        key=lambda path: int(path.name.split("_")[1]),
        reverse=True,
    )


def _read_commit(directory: Path, state_file: str) -> dict:
    manifest = json.loads((directory / "COMMIT.json").read_text(encoding="utf-8"))
    _, number, identity = directory.name.split("_")
    if (
        manifest["version"] != 1
        or manifest["id"] != identity
        or manifest["updates"] != int(number)
        or manifest["state_file"] != state_file
    ):
        raise ValueError("Checkpoint commit metadata does not match its directory")
    actual = {
        str(path.relative_to(directory)): _file_signature(path)
        for path in _checkpoint_files(directory, state_file)
    }
    if actual != manifest["files"]:
        raise ValueError("Checkpoint model or training state failed verification")
    if state_file == SACActor.state_file:
        replay_dir = directory / "replay"
        if not replay_dir.is_dir():
            raise ValueError("Checkpoint replay snapshot directory is missing")
        sizes = {path.name: path.stat().st_size for path in replay_dir.glob("*.pt")}
        if sizes != manifest["replay_files"] or any(
            size <= 0 for size in sizes.values()
        ):
            raise ValueError("Checkpoint replay snapshot failed verification")
    return manifest


def _find_recovery(root: Path, state_file: str) -> tuple[Path, dict]:
    errors = []
    for directory in _recovery_directories(root):
        try:
            manifest = _read_commit(directory, state_file)
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"{directory.name}: {error}")
            print(f"Skipping invalid recovery {errors[-1]}", flush=True)
            continue
        _publish_pointer(root, "last", directory)
        for staging in (root / "recovery").glob(".staging-*"):
            if staging.is_dir() and not staging.is_symlink():
                rmtree(staging)
        return directory, manifest
    raise ValueError(f"No complete recovery in {root}: {'; '.join(errors)}")


def _managed_run(source: Path) -> Path | None:
    if source.name == "pretrained_model":
        source = source.parent
    if source.name in {"last", "previous"}:
        source = source.parent
    if source.parent.name == "recovery":
        source = source.parent.parent
    if source.name == "checkpoints" and (source / "recovery").is_dir():
        return source.parent.resolve()
    if (source / "checkpoints" / "recovery").is_dir():
        return source.resolve()
    return None


def _jsonl_records(path: Path) -> list[dict]:
    records = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:
                break
    return records


def _replace_jsonl(path: Path, records: list[dict]) -> None:
    with TemporaryDirectory(prefix=".log-", dir=path.parent) as temp:
        staging = Path(temp) / path.name
        with staging.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
        staging.replace(path)
        _sync_directory(path.parent)


def _repair_update_log(run: Path, checkpoint: Path, manifest: dict) -> None:
    path = run / "updates.jsonl"
    row = {**manifest["metrics"], "checkpoint": str(checkpoint)}
    previous = [
        record
        for record in _jsonl_records(path)
        if record["updates"] < manifest["updates"]
    ]
    _replace_jsonl(path, [*previous, row])


def collect(
    settings: Settings,
    actor,
    directory: Path,
    *,
    mode: str,
    episodes: int | None = None,
    start_episode: int = 0,
) -> None:
    if mode != "act" and mode != settings.algorithm:
        raise ValueError(f"collect --mode {mode} requires policy.type={mode}")
    if mode == "sac":
        context = actor.replay_contract(settings, deploy_config(settings))
        save_rollout = replay.save_episode
    else:
        context = behavior_context(settings, actor)
        save_rollout = save_episode
    with open_rollout(settings, actor) as rollout:
        if mode in {"ppo", "sac"}:
            steps = 0
            for episode in _sample_episodes(
                settings, rollout, actor, start_episode, episode_limit=episodes
            ):
                save_rollout(directory / f"{mode}_rollouts", episode, context)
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


def _sample_episodes(
    settings: Settings,
    rollout: KuavoRollout,
    actor,
    start_episode: int,
    *,
    episode_limit: int | None = None,
) -> Iterator[Episode]:
    min_steps = settings.policy["min_steps_per_update"]
    steps = 0
    # A completed training episode contributes at least one control step.
    for index in range(min_steps if episode_limit is None else episode_limit):
        seed = settings.seed + start_episode + index
        episode = rollout.run_episode(actor, seed, mode=settings.algorithm)
        if episode is None or not episode.executed_steps:
            raise RuntimeError("Rollout aborted or produced no valid control steps")
        steps += episode.executed_steps
        yield episode
        if episode_limit is None and steps >= min_steps:
            break


def _load_rollouts(settings: Settings, actor, source: Path, contract: dict) -> list:
    recorded = sorted(source.glob("*.pt")) if source.is_dir() else [source]
    if not recorded:
        raise ValueError(f"No {settings.algorithm.upper()} rollout files in {source}")
    if settings.algorithm == "sac":
        return [replay.load_episode(path, contract) for path in recorded]
    return load_episodes(recorded, behavior_context(settings, actor))


def episode_offset(state: dict | None) -> int:
    if state is None:
        return 0
    if "replay" in state:
        return len(state["replay"]["seen"])
    return len(state["consumed_episodes"])


def _publish_json(path: Path, value: dict) -> None:
    with TemporaryDirectory(prefix=".record-", dir=path.parent) as temp:
        staging = Path(temp) / path.name
        _write_json(staging, value)
        staging.replace(path)
        _sync_directory(path.parent)


def _pin_evaluation(root: Path, checkpoint: Path, manifest: dict) -> Path:
    name = f"update_{manifest['updates']:06d}"
    destination = root / name
    identity = {"checkpoint_id": manifest["id"], "updates": manifest["updates"]}
    if destination.exists():
        marker = destination / "EVALUATION.json"
        if (
            marker.is_file()
            and json.loads(marker.read_text(encoding="utf-8")) == identity
        ):
            return destination
        destination = root / f"{name}_{manifest['id']}"
        if destination.exists():
            return destination
    with TemporaryDirectory(prefix=".evaluation-", dir=root) as temp:
        staging = Path(temp) / "checkpoint"
        model = staging / "pretrained_model"
        model.mkdir(parents=True)
        for source in (checkpoint / "pretrained_model").iterdir():
            if source.is_file():
                os.link(source, model / source.name)
        _sync_directory(model)
        _write_json(staging / "EVALUATION.json", identity)
        _sync_directory(staging)
        staging.rename(destination)
        _sync_directory(root)
    return destination


def _evaluate(
    rollout, actor, evaluation: Path, checkpoint_id: str, seeds: list[int]
) -> None:
    rng = random.getstate()
    devices = [actor.log_std.device] if actor.log_std.is_cuda else []
    try:
        with torch.random.fork_rng(devices=devices):
            for seed in seeds:
                episode = rollout.run_episode(actor, seed, mode="act")
                if episode is None:
                    raise RuntimeError(
                        f"Evaluation aborted at seed {seed}; resume to retry the missing episode"
                    )
                _publish_json(
                    evaluation / f"seed_{seed}.json",
                    {
                        "checkpoint_id": checkpoint_id,
                        "seed": seed,
                        "outcome": episode.outcome,
                        "executed_steps": rollout.steps,
                    },
                )
    finally:
        random.setstate(rng)


def _finish_saved_round(run, checkpoint, manifest, settings, actor, env) -> None:
    if not manifest["metrics"]["evaluation_checkpoint"]:
        return
    evaluation = _pin_evaluation(run / "checkpoints", checkpoint, manifest)
    seeds = manifest["evaluation_seeds"]
    if not seeds:
        return
    checkpoint_id = manifest["id"]
    missing = [
        seed for seed in seeds if not (evaluation / f"seed_{seed}.json").is_file()
    ]
    if missing:
        with (
            nullcontext(env)
            if env is not None
            else open_rollout(settings, actor) as rollout
        ):
            _evaluate(rollout, actor, evaluation, checkpoint_id, missing)
    path = evaluation / "summary.json"
    if path.is_file():
        return
    attempts = [
        json.loads((evaluation / f"seed_{seed}.json").read_text(encoding="utf-8"))
        for seed in seeds
    ]
    for seed, attempt in zip(seeds, attempts, strict=True):
        if attempt["seed"] != seed or attempt["checkpoint_id"] != checkpoint_id:
            raise ValueError(
                f"Evaluation result does not match checkpoint {checkpoint_id} and seed {seed}"
            )
    summary = {
        "attempts": len(attempts),
        "success_rate": fmean(item["outcome"] == "success" for item in attempts),
        "episodes": attempts,
        "updates": manifest["updates"],
        "checkpoint": str(evaluation),
        "checkpoint_id": checkpoint_id,
    }
    # The per-seed records are authoritative. Rebuild the summary log on retry
    # if an interruption occurred after appending but before marking completion.
    log = run / "evaluations.jsonl"
    rows = [
        record
        for record in _jsonl_records(log)
        if record.get("checkpoint_id") != checkpoint_id
    ]
    _replace_jsonl(log, [*rows, summary])
    _publish_json(path, summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def train(
    settings: Settings, source: Path, rollouts: Path | None, resume: bool
) -> Path:
    managed = _managed_run(source) if resume else None
    run = managed or new_run(settings.output_root, f"act_{settings.algorithm}")
    with (run / ".train.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another training process owns {run}") from error
        return _train(settings, source, rollouts, resume, run, managed is not None)


def _train(settings, source, rollouts, resume, run, managed) -> Path:
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    root = run / "checkpoints"
    output = None
    manifest = None
    if managed:
        actor_type = SACActor if settings.algorithm == "sac" else ACTActor
        output, manifest = _find_recovery(root, actor_type.state_file)
        source = output

    deploy = deploy_config(settings) if settings.algorithm == "sac" else None
    actor, state = load_actor(settings, source, deploy)
    contract = (
        actor.replay_contract(settings, deploy)
        if settings.algorithm == "sac"
        else environment_contract(settings, actor)
    )
    counters = {"updates": 0, "actor_updates": 0}
    if resume:
        if state is None:
            raise ValueError(f"--resume requires a checkpoint with {actor.state_file}")
        if state["environment"] != contract:
            raise ValueError(
                f"{settings.algorithm.upper()} resume requires the original environment contract"
            )
        counters = {key: state[key] for key in counters}
        if manifest is not None and counters["updates"] != manifest["updates"]:
            raise ValueError("Recovery round does not match its training state")

    augmentation = settings.data_augmentation
    trigger = augmentation["after_actor_updates"] if augmentation["enabled"] else None
    remaining = settings.policy["updates"] - counters["updates"]
    if remaining < 0 or (remaining == 0 and not managed):
        raise ValueError("The configured update budget has already been reached")
    count = min(remaining, 1) if rollouts else remaining
    if managed and trigger is not None and counters["actor_updates"] >= trigger:
        count = 0

    min_steps = settings.policy["min_steps_per_update"]
    save_interval = settings.policy["checkpoint_every_updates"]
    if settings.algorithm == "sac":
        buffer = replay.ReplayBuffer(
            run / "replay", settings.policy["replay_capacity"], contract
        )
        learner = OnlineSAC(actor, settings.policy, buffer)
    else:
        learner = OnlinePPO(actor, ACTValue(actor), settings.policy)
    if resume:
        learner.restore_checkpoint(state, actor.bundle.parent)
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if actor.log_std.is_cuda and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    if manifest is not None:
        _repair_update_log(run, output, manifest)

    episodes = (
        _load_rollouts(settings, actor, rollouts, contract)
        if rollouts and count
        else None
    )
    with (
        nullcontext() if rollouts or not count else open_rollout(settings, actor) as env
    ):
        if manifest is not None:
            _finish_saved_round(run, output, manifest, settings, actor, env)
        for _ in range(count):
            if not rollouts:
                episodes = list(
                    _sample_episodes(settings, env, actor, learner.episodes_seen)
                )
            executed_steps = sum(episode.executed_steps for episode in episodes)
            if executed_steps < min_steps:
                raise ValueError(
                    f"{settings.algorithm.upper()} batch has {executed_steps} control steps; "
                    f"at least {min_steps} are required"
                )
            metrics = learner.update(episodes)
            counters["updates"] += 1
            counters["actor_updates"] += int(metrics["actor_steps"] > 0)
            updates = counters["updates"]
            evaluation_checkpoint = updates % save_interval == 0
            seeds = []
            if evaluation_checkpoint and deploy is not None:
                start_seed = deploy.inference.start_seed
                seeds = list(
                    range(start_seed, start_seed + settings.policy["eval_episodes"])
                )
            metrics.update(
                updates=updates,
                actor_updates=counters["actor_updates"],
                executed_steps=executed_steps,
                evaluation_checkpoint=evaluation_checkpoint,
            )
            output, manifest = save_checkpoint(
                root, actor, learner, counters, contract, metrics, output, seeds
            )
            metrics = {**metrics, "checkpoint": str(output)}
            append_json(run / "updates.jsonl", metrics)
            print(json.dumps(metrics, ensure_ascii=False), flush=True)
            _finish_saved_round(run, output, manifest, settings, actor, env)
            if trigger is not None and counters["actor_updates"] >= trigger:
                break

    if trigger is not None and counters["actor_updates"] >= trigger:
        result_path = run / "augmentation.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result["checkpoint_id"] == manifest["id"]:
                return Path(result["pretrained_model"])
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
        _publish_json(
            result_path,
            {"checkpoint_id": manifest["id"], "pretrained_model": str(output)},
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
