"""Disk-backed replay of complete Kuavo ACT episodes."""

from __future__ import annotations

import errno
import math
import os
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import UUID

import torch

from .act import ACT_ENSEMBLE, validate_ensemble_context
from .rollout import Episode, SACTransition

SCHEMA_VERSION = 1
OUTCOMES = {"success", "failure", "timeout"}


def _episode_id(value: str) -> str:
    if not isinstance(value, str) or UUID(value).hex != value:
        raise ValueError(f"Invalid SAC episode ID {value!r}")
    return value


def validate_episode(episode: Episode, contract: dict) -> None:
    _episode_id(episode.episode_id)
    if episode.outcome not in OUTCOMES or not episode.transitions:
        raise ValueError(f"Unusable SAC episode {episode.episode_id}")
    length, action_dim = contract["action_shape"]
    for transition in episode.transitions:
        if not isinstance(transition, SACTransition):
            raise ValueError("SAC replay requires SAC transitions")
        action = transition.actions
        if (
            not isinstance(action, torch.Tensor)
            or not action.is_floating_point()
            or tuple(action.shape) != (length, action_dim)
            or not torch.isfinite(action).all()
            or action.abs().max().item() > 1
        ):
            raise ValueError(f"Invalid SAC action plan in {episode.episode_id}")
        if not 0 < len(transition.rewards) <= length or not all(
            math.isfinite(reward) for reward in transition.rewards
        ):
            raise ValueError(f"Invalid executed rewards in {episode.episode_id}")
    for observation in [
        *(item.observation for item in episode.transitions),
        episode.final_observation,
    ]:
        if observation.keys() != contract["observation_shapes"].keys():
            raise ValueError(f"SAC observation keys differ in {episode.episode_id}")
        for key, shape in contract["observation_shapes"].items():
            value = observation[key]
            if (
                not isinstance(value, torch.Tensor)
                or list(value.shape) != shape
                or not (value.dtype == torch.uint8 or value.is_floating_point())
                or (value.is_floating_point() and not torch.isfinite(value).all())
            ):
                raise ValueError(
                    f"Invalid SAC observation {key} in {episode.episode_id}"
                )
        if ACT_ENSEMBLE in observation:
            validate_ensemble_context(
                observation[ACT_ENSEMBLE],
                tuple(contract["observation_shapes"][ACT_ENSEMBLE]),
            )
    if episode.executed_steps > contract["max_episode_steps"]:
        raise ValueError(
            f"SAC episode {episode.episode_id} exceeds its control-step limit"
        )


def save_episode(directory: Path, episode: Episode, contract: dict) -> Path:
    validate_episode(episode, contract)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{episode.episode_id}.pt"
    staging = path.with_suffix(".partial")
    if path.exists():
        raise FileExistsError(path)
    try:
        torch.save(
            {
                "schema_version": SCHEMA_VERSION,
                "algorithm": "sac",
                "contract": contract,
                "episode_id": episode.episode_id,
                "outcome": episode.outcome,
                "transitions": [vars(item) for item in episode.transitions],
                "final_observation": episode.final_observation,
            },
            staging,
        )
        with staging.open("rb+") as file:
            os.fsync(file.fileno())
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return path


def load_episode(path: Path, contract: dict) -> Episode:
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("algorithm") != "sac"
        or payload["contract"] != contract
    ):
        raise ValueError(
            f"{path} has a different SAC replay format or environment contract"
        )
    return Episode(
        _episode_id(payload["episode_id"]),
        payload["outcome"],
        [SACTransition(**item) for item in payload["transitions"]],
        payload["final_observation"],
    )


@dataclass
class Entry:
    episode_id: str
    outcome: str
    blocks: int
    start: int = 0

    @property
    def size(self) -> int:
        return self.blocks - self.start


@dataclass(frozen=True)
class Sample:
    observation: dict
    actions: torch.Tensor
    rewards: list[float]
    next_observation: dict
    terminated: bool


def _link_episode(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        copyfile(source, destination)
        with destination.open("rb+") as file:
            os.fsync(file.fileno())


class ReplayBuffer:
    def __init__(self, directory: Path, capacity: int, contract: dict):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.capacity = capacity
        self.contract = contract
        self.entries: deque[Entry] = deque()
        self.seen: set[str] = set()
        self.seen_chunks = 0
        self.size = 0

    def _path(self, episode_id: str) -> Path:
        return self.directory / f"{episode_id}.pt"

    def add(self, episode: Episode) -> None:
        if episode.episode_id in self.seen:
            raise ValueError(
                f"SAC replay already contains episode {episode.episode_id}"
            )
        save_episode(self.directory, episode, self.contract)
        entry = Entry(episode.episode_id, episode.outcome, len(episode.transitions))
        self.entries.append(entry)
        self.seen.add(episode.episode_id)
        self.size += entry.blocks
        self.seen_chunks += entry.blocks
        while self.size > self.capacity:
            oldest = self.entries[0]
            removed = min(oldest.size, self.size - self.capacity)
            oldest.start += removed
            self.size -= removed
            if not oldest.size:
                self._path(oldest.episode_id).unlink()
                self.entries.popleft()

    def sample(self, size: int, *, success_only: bool = False) -> list[Sample]:
        entries = [
            entry
            for entry in self.entries
            if not success_only or entry.outcome == "success"
        ]
        if not entries:
            return []
        episodes = {}
        batch = []
        for entry in random.choices(
            entries, weights=[entry.size for entry in entries], k=size
        ):
            if entry.episode_id not in episodes:
                episodes[entry.episode_id] = load_episode(
                    self._path(entry.episode_id), self.contract
                )
            episode = episodes[entry.episode_id]
            index = random.randrange(entry.start, entry.blocks)
            item = episode.transitions[index]
            last = index == entry.blocks - 1
            batch.append(
                Sample(
                    item.observation,
                    item.actions,
                    item.rewards,
                    episode.final_observation
                    if last
                    else episode.transitions[index + 1].observation,
                    last and episode.outcome != "timeout",
                )
            )
        return batch

    def save_checkpoint(self, directory: Path) -> dict:
        directory.mkdir()
        for entry in self.entries:
            path = self._path(entry.episode_id)
            _link_episode(path, directory / path.name)
        return {
            "entries": [vars(entry).copy() for entry in self.entries],
            "seen": sorted(self.seen),
            "seen_chunks": self.seen_chunks,
        }

    def restore_checkpoint(self, directory: Path, state: dict) -> None:
        entries = deque(Entry(**item) for item in state["entries"])
        seen = {_episode_id(value) for value in state["seen"]}
        active = {_episode_id(entry.episode_id) for entry in entries}
        size = sum(entry.size for entry in entries)
        seen_chunks = state["seen_chunks"]
        if (
            not active <= seen
            or len(active) != len(entries)
            or any(
                entry.outcome not in OUTCOMES or not 0 <= entry.start < entry.blocks
                for entry in entries
            )
            or not 0 <= size <= self.capacity
            or seen_chunks < max(size, len(seen))
        ):
            raise ValueError("Invalid SAC replay checkpoint index")
        for entry in entries:
            path = self._path(entry.episode_id)
            source = directory / path.name
            if path.exists() and path.samefile(source):
                continue
            with TemporaryDirectory(prefix=".restore-", dir=self.directory) as temp:
                staging = Path(temp) / path.name
                _link_episode(source, staging)
                staging.replace(path)
        # A stopped round may have added episodes to the active buffer before
        # publishing its checkpoint. The committed index defines the restored set.
        for path in self.directory.iterdir():
            if path.suffix not in {".pt", ".partial"}:
                continue
            try:
                episode_id = _episode_id(path.stem)
            except ValueError:
                continue
            if path.suffix == ".partial" or episode_id not in active:
                path.unlink()
        self.entries = entries
        self.seen = seen
        self.seen_chunks = seen_chunks
        self.size = size
