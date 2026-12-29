"""Validate ACT queue and temporal ensemble records and index on-disk transitions."""

import json
import re
import time
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np

from kuavo_deploy.utils.policy_loader_posttrain import mask_spec

from .recording import SCHEMA, eligible, read_json

GRIP = [7, 15]
ARMS = [*range(7), *range(8, 15)]
EXPERT_SOURCE = "expert_rosbag"


def duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}分{seconds:02d}秒"


class EpisodeProgress:
    """Report completed episodes and control steps, even on a slow filesystem."""

    def __init__(self, label, total):
        self.label = label
        self.total = total
        self.done = self.steps = 0
        self.start = self.last = time.monotonic()
        if total:
            print(f"{label} 0/{total} episodes", flush=True)

    def advance(self, steps):
        self.done += 1
        self.steps += steps
        now = time.monotonic()
        if self.done in (1, self.total) or self.done % 10 == 0 or now - self.last >= 15:
            elapsed = now - self.start
            remaining = elapsed * (self.total - self.done) / self.done
            print(
                f"{self.label} {self.done}/{self.total} episodes steps={self.steps} "
                f"elapsed={duration(elapsed)} ETA={duration(remaining)}",
                flush=True,
            )
            self.last = now


def decode_observation(arrays, shapes, prefix=""):
    observation = {}
    for key, shape in shapes.items():
        value = arrays[prefix + key]
        if list(value.shape) != shape:
            raise ValueError(f"{key} has shape {value.shape}, expected {shape}")
        if key.startswith("observation.images.") and value.dtype == np.uint8:
            value = value.astype(np.float32) / 255
        observation[key] = value
    return observation


def valid_episodes(root):
    for folder in [root] if (root / "episode.json").is_file() else sorted(root.iterdir()):
        if not folder.is_dir() or not re.fullmatch(r"\d{8}_\d{6}_[a-f0-9]{12}", folder.name):
            continue
        episode = read_json(folder / "episode.json")
        if episode["schema"] != SCHEMA:
            raise ValueError(f"Unknown episode version: {folder}")
        if episode["trainable"]:
            yield folder, episode


def discounted_return(reward, gamma):
    values = np.empty(len(reward), dtype=float)
    remaining = 0.0
    for i in range(len(reward) - 1, -1, -1):
        remaining = reward[i] + gamma * remaining
        values[i] = remaining
    return values


def bundle_fingerprints(base):
    paths = [base / "config.json", base / "model.safetensors", *sorted(base.glob("policy_*"))]
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        for processor in read_json(base / name)["steps"]:
            state_file = processor.get("state_file")
            if state_file and (base / state_file) not in paths:
                raise ValueError(f"Missing processor state file: {base / state_file}")
    results = {}
    for path in paths:
        with path.open("rb") as stream:
            results[path.name] = file_digest(stream, "sha256").hexdigest()
    return results


def check_model(base):
    config = read_json(base / "config.json")
    features = config["input_features"]
    cameras = {f"observation.images.{k}" for k in ("head_cam_h", "wrist_cam_l", "wrist_cam_r")}
    if (
        config["type"] != "act"
        or set(features) != cameras | {"observation.state"}
        or features["observation.state"]["shape"] != [16]
        or config["output_features"]["action"]["shape"] != [16]
    ):
        raise ValueError("Expected three-camera ACT with 16-D bimanual state and action")
    if any(len(features[k]["shape"]) != 3 or features[k]["shape"][0] != 3 for k in cameras):
        raise ValueError("Expected RGB cameras in CHW layout")
    coeff = config.get("temporal_ensemble_coeff")
    horizon = config["n_action_steps"]
    if not 1 <= horizon <= config["chunk_size"] or (
        coeff is not None and (horizon != 1 or not np.isfinite(coeff))
    ):
        raise ValueError("Temporal ensemble requires n_action_steps=1")
    return config


@dataclass(frozen=True)
class Transition:
    index: int
    current: Path
    after: Path
    origin: Path
    offset: int
    plan: np.ndarray
    action: np.ndarray
    mean: np.ndarray
    reward: float | None
    done: bool
    command_started_ns: int
    history: np.ndarray | None = None
    counts: np.ndarray | None = None


@dataclass
class Episode:
    folder: Path
    outcome: str
    steps: list[Transition]
    collection: str
    identity: dict


def review_recordings(root):
    folders = {path.parent for path in root.rglob("metadata.json")}
    folders.update(path for path in root.iterdir() if (path / "metadata.json").is_file())
    if not folders:
        print(f"NO_RECORDINGS {root} entries={[p.name for p in sorted(root.iterdir())]}", flush=True)
    for folder in sorted({path.resolve() for path in folders}):
        final = folder / "episode.json"
        capture = folder / "capture.json"
        path = final if final.is_file() else capture
        if not path.is_file():
            print(f"SKIP {folder} no finalized capture or episode.json", flush=True)
            continue
        record = read_json(path)
        if record.get("completed_steps", 0) < 1:
            print(f"SKIP {folder} zero completed steps ({record.get('stop_reason')})", flush=True)
            continue
        if (
            not (folder / "observation_00000000.npz").is_file()
            or len(list(folder.glob("step_*.npz"))) != record["completed_steps"]
        ):
            print(f"SKIP {folder} incomplete recorded frames", flush=True)
            continue
        print(
            f"RECORDING {folder} outcome={record.get('human_outcome', 'unlabeled')} "
            f"trainable={record.get('trainable', False)} stop={record.get('stop_reason')}",
            flush=True,
        )
        yield folder, record


class Replay:
    def __init__(self, base, roots, *, review=False):
        self.base = base
        self.fingerprints = bundle_fingerprints(base)
        self.mask = mask_spec(base)
        config = check_model(base)
        self.shapes = {k: v["shape"] for k, v in config["input_features"].items()}
        self.chunk = config["chunk_size"]
        self.horizon = config["n_action_steps"]
        self.coeff = config.get("temporal_ensemble_coeff")
        self.context_size = self.horizon * 16 + 1 if self.coeff is None else (self.chunk - 1) * 17
        self.rate = None
        self.episodes = []
        self.limits = None
        self.prompt = None
        seen = set()
        sources = set()
        discover = review_recordings if review else valid_episodes
        records = [item for root in roots for item in discover(root)]
        progress = EpisodeProgress("Building Replay", len(records))
        for folder, record in records:
            target = folder.resolve(strict=True)
            if folder.name in seen or target in sources:
                raise ValueError(f"Duplicate episode ID: {folder.name}")
            seen.add(folder.name)
            sources.add(target)
            episode = self.read_episode(folder, record, review=review)
            self.episodes.append(episode)
            progress.advance(len(episode.steps))
        self.episodes.sort(key=lambda ep: ep.folder.name.removeprefix(".pending_"))
        if not self.episodes and not review:
            raise ValueError("No complete trainable episodes")

    def read_episode(self, folder, record, *, review=False):
        meta = read_json(folder / "metadata.json")
        expert = meta.get("source") == EXPERT_SOURCE
        if expert:
            conditioning = meta["queue_conditioning"]
            if not conditioning["kind"] or conditioning["checkpoint_files_sha256"] != self.fingerprints:
                raise ValueError(f"{folder.name}: incompatible offline expert queue conditioning")
        expected = {
            "schema": SCHEMA,
            "input_shapes": self.shapes,
            "chunk_size": self.chunk,
            "n_action_steps": self.horizon,
            "temporal_ensemble_coeff": self.coeff,
            "mask": self.mask,
        }
        # Behavior weights may differ from both the frozen reference and the initial Actor.
        behavior = meta["queue_conditioning" if expert else "checkpoint_files_sha256"]
        if expert:
            behavior = behavior["checkpoint_files_sha256"]
        if not behavior.get("model.safetensors") or any(
            behavior.get(k) != v for k, v in self.fingerprints.items() if k.startswith("policy_")
        ):
            raise ValueError(f"{folder}: incompatible preprocessing or missing behavior identity")
        rate = float(meta["ros_rate"])
        if not np.isfinite(rate) or rate <= 0 or (self.rate is not None and self.rate != rate):
            raise ValueError(f"{folder}: inconsistent control frequency")
        self.rate = rate
        for key, value in expected.items():
            if meta[key] != value:
                raise ValueError(f"{folder.name}: incompatible {key}")
        limits = meta["deploy"]["env"]["limits"]
        bounds = tuple(
            np.asarray(
                [
                    *limits["joint_q"][k][:7],
                    limits["gripper"][k][0],
                    *limits["joint_q"][k][7:],
                    limits["gripper"][k][1],
                ],
                dtype=np.float32,
            )
            for k in ("min", "max")
        )
        if self.limits is None:
            self.limits, self.prompt = bounds, meta["task_prompt"]
        if (
            any(not np.array_equal(a, b) for a, b in zip(self.limits, bounds, strict=True))
            or self.prompt != meta["task_prompt"]
            or not np.all(bounds[0] < bounds[1])
        ):
            raise ValueError(f"{folder.name}: action ranges or task prompt mismatch")
        count = record["completed_steps"]
        outcome = record.get("human_outcome", "unlabeled") if review else record["human_outcome"]
        has_return = not review or record.get("trainable") is True
        if (
            count < 1
            or record.get("schema") != SCHEMA
            or len(list(folder.glob("step_*.npz"))) != count
            or not (folder / "observation_00000000.npz").is_file()
        ):
            raise ValueError(f"{folder.name}: incomplete recorded frames or incompatible format")
        if has_return and (
            not eligible(folder, record, record["child_return_code"])
            or outcome not in {"success", "failure"}
            or record["terminal_step"] != count - 1
            or record["terminal_reward"] != int(outcome == "success")
            or record["error"] is not None
            or record["unfinished_step"] is not None
        ):
            raise ValueError(f"{folder.name}: invalid terminal or step count")
        action_fields = ["action_sent", "action_mean", "hand_targets_sent"]
        if not expert:
            std = np.asarray(meta["exploration_std"])
            cap = np.asarray(meta["exploration_abs_limit"])
            if (
                std.shape != (16,)
                or cap.shape != (16,)
                or not np.isfinite(std).all()
                or not np.isfinite(cap).all()
                or np.any(std < 0)
                or np.any(cap < 0)
                or not np.array_equal(std > 0, cap > 0)
            ):
                raise ValueError(f"{folder.name}: inconsistent collection noise metadata")
            action_fields.extend(("action_requested", "action_noise"))
        collection = EXPERT_SOURCE if expert else "base_noise" if std.any() else "base"
        steps = []
        current = folder / "observation_00000000.npz"
        for index in range(count):
            after = folder / f"step_{index:08d}.npz"
            with np.load(after, allow_pickle=False) as data:
                details = json.loads(data["metadata"].item())
                plan_id, offset = divmod(index, self.horizon)
                if (details["index"], details["act_plan_id"], details["step_in_act_plan"]) != (
                    index,
                    plan_id,
                    offset,
                ):
                    raise ValueError(f"{after}: ACT plan and offset discontinuity")
                if offset == 0:
                    origin = current
                    plan = data["act_plan_normalized"]
                    if plan.shape != (self.chunk, 16) or not np.isfinite(plan).all():
                        raise ValueError(f"{after}: invalid normalized plan")
                elif "act_plan_normalized" in data:
                    raise ValueError(f"{after}: unexpected replan inside the action queue")
                history = counts = None
                if self.coeff is not None and index:
                    history = data["ensemble_actions_before"]
                    counts = data["ensemble_counts_before"]
                    if (
                        history.shape != (self.chunk - 1, 16)
                        or not np.isfinite(history).all()
                        or counts.shape != (self.chunk - 1, 1)
                        or not np.array_equal(
                            counts[:, 0], np.minimum(index, np.arange(self.chunk - 1, 0, -1))
                        )
                    ):
                        raise ValueError(f"{after}: invalid temporal ensemble history")
                action, mean = data["action_sent"], data["action_mean"]
                for key in action_fields:
                    value = data[key]
                    if (
                        value.shape != ((12,) if key == "hand_targets_sent" else (16,))
                        or not np.isfinite(value).all()
                    ):
                        raise ValueError(f"{after}: invalid {key}")
                if expert:
                    hand = data["hand_targets_sent"]
                    if (
                        np.any(hand < 0)
                        or np.any(hand > 100)
                        or not np.allclose(action[GRIP], hand[[0, 6]] / 100, rtol=0, atol=1e-6)
                    ):
                        raise ValueError(f"{after}: expert grip differs from recorded hand commands")
                else:
                    noise = data["action_noise"]
                    if np.any(np.abs(noise) > cap + 1e-8) or np.any(noise[std == 0] != 0):
                        raise ValueError(f"{after}: recorded noise disagrees with episode metadata")
                if np.any(action < bounds[0] - 1e-6) or np.any(action > bounds[1] + 1e-6):
                    raise ValueError(f"{after}: sent action outside recorded bounds")
                done = index == count - 1
                if not done and (details["env_terminated"] or details["env_truncated"]):
                    raise ValueError(f"{after}: transition after an environment terminal")
                reward = None
                if has_return:
                    reward = float(record["terminal_reward"]) if done else 0.0
                steps.append(
                    Transition(
                        index,
                        current,
                        after,
                        origin,
                        offset,
                        plan,
                        action,
                        mean,
                        reward,
                        done,
                        details["command_started"]["monotonic_ns"],
                        history,
                        counts,
                    )
                )
                current = after
        identity = {"behavior_sha256": behavior["model.safetensors"]}
        outcome_file = "episode.json" if (folder / "episode.json").is_file() else "capture.json"
        for name in (outcome_file, "metadata.json", "post_train.yaml"):
            path = folder / name
            with path.open("rb") as stream:
                identity[name] = file_digest(stream, "sha256").hexdigest()
        return Episode(folder, outcome, steps, collection, identity)

    def observation(self, path):
        prefix = "next." if path.name.startswith("step_") else ""
        try:
            with np.load(path, allow_pickle=False) as data:
                obs = decode_observation(data, self.shapes, prefix)
        except Exception as exc:
            exc.add_note(f"Observation file: {path}")
            raise
        if any(not np.isfinite(value).all() for value in obs.values()):
            raise ValueError(f"{path}: non-finite observation")
        return obs

    def summary(self, episodes=None):
        if episodes is None:
            episodes = self.episodes
        return {
            "episodes": [
                {
                    "id": ep.folder.name,
                    "steps": len(ep.steps),
                    "label": ep.outcome,
                    "collection": ep.collection,
                    "identity": ep.identity,
                }
                for ep in episodes
            ],
            "steps": sum(len(ep.steps) for ep in episodes),
            "act_horizon": self.horizon,
            "chunk_size": self.chunk,
            "base_files": self.fingerprints,
        }

    def verify_frames(self):
        progress = EpisodeProgress("Checking observations", len(self.episodes))
        for episode in self.episodes:
            self.observation(episode.steps[0].current)
            for row in episode.steps:
                self.observation(row.after)
            progress.advance(len(episode.steps))
