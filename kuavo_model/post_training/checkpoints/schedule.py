"""Committed recovery generations and pinned native evaluation snapshots.

Numeric directories are published by workspace only after export validation and
complete training-state writing. Metadata in those committed directories is the
source of truth; a stale manifest/last link can be reconstructed after a crash.
"""

from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

from .exporter import update_last_pointer


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


class CheckpointSchedule:
    def __init__(self, root, marker):
        self.root = Path(root).resolve()
        self.directory = self.root / "checkpoints"
        if self.directory.is_symlink() or not self.directory.is_dir():
            raise ValueError("The scheduled checkpoint store must be an owned ordinary directory")
        self.marker = deepcopy(marker)
        self.settings = marker["settings"]
        self.manifest = self.root / "evaluation_checkpoints.json"
        self.lock_stream = None
        self.policy_path = self.directory / ".recovery_policy.json"
        self.recovery_policy = None
        if not self.valid_recovery_interval(self.settings["recovery_every_updates"]):
            raise ValueError("Invalid original recovery frequency")
        self._read_recovery_policy()

    def _read_recovery_policy(self):
        self.recovery_policy = None
        if self.policy_path.is_file():
            policy = json.loads(self.policy_path.read_text())
            if (policy.get("format_version") != 1 or policy.get("experiment_id") != self.marker["experiment_id"]
                    or policy.get("start_update") != self.start_update
                    or not self.valid_recovery_interval(policy.get("every_updates"))
                    or not isinstance(policy.get("changes"), list)):
                raise ValueError("Invalid recovery policy or policy belongs to another experiment")
            self.recovery_policy = policy

    def acquire(self):
        self.lock_stream = (self.directory / ".training.lock").open("a")
        try:
            fcntl.flock(self.lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # A reader may have been constructed before a prior writer changed
            # the policy. Refresh under the lock before modifying its history.
            self._read_recovery_policy()
        except BaseException:
            self.lock_stream.close()
            self.lock_stream = None
            raise RuntimeError("Another process owns this scheduled training experiment")

    def release(self):
        if self.lock_stream is not None:
            self.lock_stream.close()
            self.lock_stream = None

    @classmethod
    def create(cls, root, settings, evaluation, deploy_text, policy_type, *, start_update=0, parent=None):
        if type(start_update) is not int or start_update < 0 or start_update % settings["recovery_every_updates"]:
            raise ValueError("A phase must start at a nonnegative recovery boundary")
        if start_update and (not isinstance(parent, dict) or parent.get("update_index") != start_update
                             or not parent.get("training_state")):
            raise ValueError("A continuation phase must record its parent training checkpoint")
        root = Path(root).resolve()
        directory = root / "checkpoints"
        directory.mkdir(exist_ok=False)
        frozen = root / "scheduled_deploy_total.yaml"
        frozen.write_text(deploy_text, encoding="utf-8")
        marker = {"format_version": 1, "experiment_id": uuid.uuid4().hex,
                  "experiment_root": str(root), "settings": deepcopy(settings),
                  "evaluation": deepcopy(evaluation), "deploy_config": str(frozen),
                  "deploy_sha256": hashlib.sha256(deploy_text.encode()).hexdigest(),
                  "policy_type": policy_type}
        if start_update:
            # v1 readers must reject a phase whose counters do not begin at 0.
            marker.update(format_version=2, start_update=start_update, parent=deepcopy(parent))
        atomic_json(directory / ".schedule.json", marker)
        return cls(root, marker)

    @classmethod
    def open(cls, root, settings):
        root = Path(root).resolve(strict=True)
        marker = json.loads((root / "checkpoints/.schedule.json").read_text())
        # Keep the original identity in saved optimizer/RNG states. Saving
        # frequency can change without changing learning/evaluation semantics.
        def frozen(values):
            return {key: value for key, value in values.items() if key != "recovery_every_updates"}
        if (marker.get("format_version") not in {1, 2} or marker.get("experiment_root") != str(root)
                or frozen(marker.get("settings", {})) != frozen(settings)):
            raise ValueError("Scheduled experiment root/settings changed; start a new experiment to change its schedule")
        if marker["format_version"] == 2 and (
                type(marker.get("start_update")) is not int or marker["start_update"] <= 0
                or marker["start_update"] % marker["settings"]["recovery_every_updates"]
                or not isinstance(marker.get("parent"), dict)
                or marker["parent"].get("update_index") != marker["start_update"]
                or not marker["parent"].get("training_state")):
            raise ValueError("Invalid continuation phase provenance/start boundary")
        result = cls(root, marker)
        if not result.valid_recovery_interval(settings.get("recovery_every_updates")):
            raise ValueError("Recovery frequency must be a positive integer divisor of the evaluation interval")
        return result

    @property
    def start_update(self):
        return self.marker.get("start_update", 0)

    @property
    def target_update(self):
        return self.start_update + self.settings["evaluation_every_updates"] * self.settings["evaluation_checkpoint_count"]

    def valid_recovery_interval(self, value):
        return type(value) is int and value > 0 and self.settings["evaluation_every_updates"] % value == 0

    @property
    def recovery_every_updates(self):
        return (self.recovery_policy["every_updates"] if self.recovery_policy is not None
                else self.settings["recovery_every_updates"])

    def configure_recovery(self, every_updates, at_update):
        if self.lock_stream is None or self.lock_stream.closed:
            raise RuntimeError("Acquire the experiment writer lock before changing recovery frequency")
        if not self.valid_recovery_interval(every_updates):
            raise ValueError("Recovery frequency must be a positive integer divisor of the evaluation interval")
        previous = self.recovery_every_updates
        if previous == every_updates:
            return False
        changes = list(self.recovery_policy["changes"]) if self.recovery_policy is not None else []
        changes.append({"at_update": int(at_update), "previous_every_updates": previous,
                        "every_updates": every_updates})
        policy = {"format_version": 1, "experiment_id": self.marker["experiment_id"],
                  "start_update": self.start_update, "every_updates": every_updates, "changes": changes}
        atomic_json(self.policy_path, policy)
        self.recovery_policy = policy
        return True

    def due(self, update):
        return update >= self.start_update and (update - self.start_update) % self.recovery_every_updates == 0

    def pinned(self, update):
        return update > self.start_update and (update - self.start_update) % self.settings["evaluation_every_updates"] == 0

    def identity(self):
        result = {"experiment_root": str(self.root), "experiment_id": self.marker["experiment_id"],
                  "settings": deepcopy(self.settings)}
        if self.marker["format_version"] == 2:
            result["start_update"] = self.start_update
        return result

    def metadata(self, update):
        return {"checkpoint_schedule": self.identity(), "evaluation_checkpoint": self.pinned(update),
                "recovery_every_updates": self.recovery_every_updates}

    def records(self):
        records = []
        for path in sorted(self.directory.iterdir()):
            if not path.name.isdigit():
                continue
            if path.is_symlink() or path.resolve().parent != self.directory:
                raise RuntimeError(f"Unexpected scheduled checkpoint path: {path}")
            metadata = json.loads((path / "pretrained_model/post_training_metadata.json").read_text())
            validation = json.loads((path / "validation.json").read_text())
            index = int(path.name)
            interval = metadata.get("recovery_every_updates", self.settings["recovery_every_updates"])
            if (metadata.get("checkpoint_schedule") != self.identity()
                    or metadata.get("update_index") != index
                    or metadata.get("evaluation_checkpoint") != self.pinned(index)
                    or index < self.start_update or index > self.target_update
                    or not self.valid_recovery_interval(interval) or (index - self.start_update) % interval
                    or validation.get("native_roundtrip") != "passed"
                    or not (path / "pretrained_model/model.safetensors").is_file()):
                raise RuntimeError(f"Invalid committed scheduled checkpoint: {path}")
            records.append({"update_index": index, "total_env_steps": metadata["total_env_steps"],
                            "pretrained_path": str(path / "pretrained_model"),
                            "recovery": (path / "training_state/state.pt").is_file(),
                            "recovery_every_updates": interval,
                            "evaluation_checkpoint": self.pinned(index)})
        return records

    def latest(self):
        recovery = [row for row in self.records() if row["recovery"]]
        if not recovery:
            raise RuntimeError("No complete scheduled recovery checkpoint")
        return self.directory / f"{recovery[-1]['update_index']:06d}"

    def publish(self, prune=True):
        records = self.records()
        recovery = [row for row in records if row["recovery"]]
        if not recovery:
            raise RuntimeError("Cannot publish a schedule without a recovery state")
        evaluations = [{key: row[key] for key in ("update_index", "total_env_steps", "pretrained_path")}
                       for row in records if row["evaluation_checkpoint"]]
        expected = list(range(self.start_update + self.settings["evaluation_every_updates"],
                              evaluations[-1]["update_index"] + 1,
                              self.settings["evaluation_every_updates"])) if evaluations else []
        if [row["update_index"] for row in evaluations] != expected:
            raise RuntimeError("Evaluation checkpoint sequence has a gap")
        manifest = {**self.marker, "checkpoints": evaluations,
                    "recovery_policy": {"every_updates": self.recovery_every_updates,
                                        "keep_recovery": self.settings["keep_recovery"]},
                    "complete": len(evaluations) == self.settings["evaluation_checkpoint_count"]}
        atomic_json(self.manifest, manifest)
        retained = recovery[-self.settings["keep_recovery"]:]
        update_last_pointer(self.directory, self.directory / f"{retained[-1]['update_index']:06d}")
        if len(retained) > 1:
            temporary = self.directory / (".previous_" + uuid.uuid4().hex)
            temporary.symlink_to(f"{retained[-2]['update_index']:06d}", target_is_directory=True)
            temporary.replace(self.directory / "previous")
        # Commit the new manifest and recovery pointers BEFORE deleting an old
        # state. Pinned native bundles survive removal of their optimizer state.
        if prune:
            retained_indices = {row["update_index"] for row in retained}
            for row in records:
                if row["update_index"] in retained_indices:
                    continue
                path = self.directory / f"{row['update_index']:06d}"
                if row["evaluation_checkpoint"]:
                    (path / "training_state/state.pt").unlink(missing_ok=True)
                else:
                    # Retire atomically before recursive deletion. A crash in
                    # rmtree must not leave a half-deleted numeric directory
                    # that would prevent discovery of valid recovery states.
                    retired = self.directory / (".retired_" + path.name + "_" + uuid.uuid4().hex)
                    path.rename(retired)
                    shutil.rmtree(retired)
        return manifest
