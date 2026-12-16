from __future__ import annotations

import copy
import json
import threading
import time
from dataclasses import asdict
from pathlib import Path

from .backends import Outcome
from .rollout import Episode, Transition

SCHEMA_VERSION = 1


def save_episode(directory: Path, episode: Episode, context: dict) -> Path:
    import torch

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{episode.episode_id}.pt"
    staging = path.with_suffix(".partial")
    # asdict deep-copies tensors. Build the payload without duplicating RGB frames.
    payload = {
        "schema_version": SCHEMA_VERSION,
        "context": context,
        "episode_id": episode.episode_id,
        "outcome": episode.outcome,
        "transitions": [vars(item) for item in episode.transitions],
        "final_observation": episode.final_observation,
    }
    try:
        torch.save(payload, staging)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return path


def load_episodes(paths: list[Path], context: dict) -> list[Episode]:
    import torch

    episodes = []
    seen = set()
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["schema_version"] != SCHEMA_VERSION or payload["context"] != context:
            raise ValueError(
                f"{path} was recorded with a different policy or environment contract"
            )
        key = payload["episode_id"]
        if key in seen:
            raise ValueError(f"Duplicate PPO episode {key}")
        seen.add(key)
        episodes.append(
            Episode(
                key,
                payload["outcome"],
                [Transition(**item) for item in payload["transitions"]],
                payload["final_observation"],
            )
        )
    return episodes


def append_json(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(value, ensure_ascii=False) + "\n")


def converter_topics(profile: dict) -> list[str]:
    from omegaconf import OmegaConf
    from kuavo_data.common import kuavo_dataset

    kuavo_dataset.init_parameters(OmegaConf.create({"dataset": profile}))
    reader = kuavo_dataset.KuavoRosbagReader()
    eef = {"rq2f85": "rq2f85", "leju_claw": "claw", "qiangnao": "qiangnao"}[
        profile["eef_type"]
    ]
    keys = [
        "observation.state",
        "action",
        "action.kuavo_arm_traj",
        f"observation.{eef}",
        f"action.{eef}",
        *kuavo_dataset.DEFAULT_CAMERA_NAMES,
    ]
    return list(dict.fromkeys(reader._topic_process_map[key]["topic"] for key in keys))


class SuccessBagRecorder:
    """Keep one pending bag and publish it only on a confirmed success."""

    def __init__(self, directory: Path, profile: dict, aliases: dict, provenance: dict):
        import rospy
        import rosbag
        from roslib.message import get_message_class

        self.ros = rospy
        self.rosbag = rosbag
        self.directory = directory
        self.success = directory / "success_bags"
        self.success.mkdir(parents=True, exist_ok=False)
        self.provenance = provenance
        self.profile = profile
        self.lock = threading.Lock()
        self.bag = None
        self.pending = None
        self.counts = {}
        self.error = None
        topics = {
            canonical: aliases.get(canonical, canonical)
            for canonical in converter_topics(profile)
        }
        unknown = set(aliases) - topics.keys()
        if unknown:
            raise ValueError(
                f"Bag aliases do not match converter topics: {sorted(unknown)}"
            )
        deadline = time.monotonic() + 10
        while True:
            live = dict(rospy.get_published_topics())
            missing = set(topics.values()) - live.keys()
            if not missing:
                break
            if rospy.is_shutdown() or time.monotonic() >= deadline:
                raise RuntimeError(f"Missing required bag topics: {sorted(missing)}")
            time.sleep(0.1)
        self.subscribers = []
        try:
            for canonical, source in topics.items():
                message_type = get_message_class(live[source])
                if message_type is None:
                    raise ValueError(
                        f"Unknown ROS message type {live[source]} for {source}"
                    )
                self.subscribers.append(
                    rospy.Subscriber(
                        source,
                        message_type,
                        self._record,
                        callback_args=canonical,
                        queue_size=50,
                        buff_size=2**24,
                    )
                )
            while not all(
                subscriber.get_num_connections() for subscriber in self.subscribers
            ):
                if rospy.is_shutdown() or time.monotonic() >= deadline:
                    raise RuntimeError(
                        "The recorder could not connect to every required ROS publisher"
                    )
                time.sleep(0.1)
        except BaseException:
            self.close()
            raise
        self.topics = topics
        (directory / "profile.json").write_text(
            json.dumps(profile, indent=2), encoding="utf-8"
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def start(self, episode_id: str) -> None:
        with self.lock:
            self.episode_id = episode_id
            self.pending = self.directory / f"{episode_id}.bag.partial"
            self.bag = self.rosbag.Bag(str(self.pending), "w")
            self.counts = dict.fromkeys(self.topics, 0)
            self.error = None

    def _record(self, message, topic: str) -> None:
        with self.lock:
            if self.bag is None or self.error is not None:
                return
            try:
                now = self.ros.Time.now()
                if hasattr(message, "header") and message.header.stamp.is_zero():
                    # Several SDK command publishers leave header.stamp unset.
                    message = copy.copy(message)
                    message.header = copy.copy(message.header)
                    message.header.stamp = now
                self.bag.write(topic, message, now)
                self.counts[topic] += 1
            except Exception as error:
                self.error = error

    def finish(self, outcome: Outcome, steps: int) -> None:
        with self.lock:
            if self.pending is None:
                return
            pending, self.pending = self.pending, None
            bag, self.bag = self.bag, None
            error = self.error
            missing = [topic for topic, count in self.counts.items() if not count]
            row = {
                **self.provenance,
                **asdict(outcome),
                "episode_id": self.episode_id,
                "steps": steps,
                "bag": None,
            }
            try:
                if bag is not None:
                    bag.close()
                if error is not None or (outcome.kind == "success" and missing):
                    row.update(
                        kind="invalid",
                        reason=str(error) if error else f"missing topics: {missing}",
                    )
                elif outcome.kind == "success":
                    dest = self.success / f"{self.episode_id}.bag"
                    pending.replace(dest)
                    row["bag"] = str(dest.relative_to(self.directory))
            finally:
                pending.unlink(missing_ok=True)
                append_json(self.directory / "episodes.jsonl", row)
            if error is not None:
                raise RuntimeError("ROS bag recording failed") from error

    def close(self) -> None:
        try:
            self.finish(Outcome("abort", "recorder closed"), 0)
        finally:
            for subscriber in self.subscribers:
                subscriber.unregister()
