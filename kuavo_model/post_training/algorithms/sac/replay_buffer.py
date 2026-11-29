"""Bounded replay index with content-addressed RGB frames shared by checkpoints.

Only the small replay index/RNG is snapshotted at an update boundary. Immutable
frame blobs survive until no live replay or retained recovery manifest uses
them. Trusted local .pt records contain tensors, never model objects.
"""

from collections import deque
import hashlib
import json
from pathlib import Path
import re
import shutil
import uuid

import torch

from ...common.transitions import cpu_snapshot


class ReplayBuffer:
    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.records = deque(maxlen=capacity)
        self.generator = torch.Generator().manual_seed(seed)
        self.directory = None
        self._verified_frames = {}

    def bind(self, experiment_root):
        destination = Path(experiment_root) / "replay/frames"
        destination.mkdir(parents=True, exist_ok=True)
        if self.directory is not None and destination.resolve() != self.directory.resolve():
            # export-only from full state creates a new experiment; preserve
            # its replay rather than rebinding an index to an empty directory.
            for name in self.frame_references():
                target = destination / (name + ".pt")
                if not target.exists():
                    temporary = target.with_name(target.name + ".tmp_" + uuid.uuid4().hex)
                    try:
                        shutil.copyfile(self.directory / target.name, temporary)
                        temporary.replace(target)
                    finally:
                        temporary.unlink(missing_ok=True)
        self.directory = destination

    def __len__(self):
        return len(self.records)

    @staticmethod
    def _frame_digest(frame):
        frame = frame.detach().cpu().contiguous()
        header = f"{frame.dtype}:{tuple(frame.shape)}:".encode()
        return hashlib.sha256(header + frame.numpy().tobytes()).hexdigest()

    def _put_frame(self, frame):
        frame = frame.detach().cpu().contiguous()
        digest = self._frame_digest(frame)
        path = self.directory / (digest + ".pt")
        if not path.is_file():
            temporary = path.with_name(path.name + ".tmp_" + uuid.uuid4().hex)
            try:
                torch.save(frame, temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return digest

    def _get_frame(self, name):
        if not re.fullmatch(r"[a-f0-9]{64}", name):
            raise ValueError("Invalid replay frame identity")
        path = self.directory / (name + ".pt")
        stat = path.stat()
        signature = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        frame = torch.load(path, map_location="cpu", weights_only=True)
        if self._verified_frames.get(name) != signature:
            if self._frame_digest(frame) != name:
                raise ValueError("Replay frame checksum mismatch")
            self._verified_frames[name] = signature
        return frame

    def _pack_observation(self, observation):
        packed = {}
        for key, value in observation.items():
            if value.dtype == torch.uint8 and value.ndim == 5 and value.shape[0] == 1:
                packed[key] = {"frames": [self._put_frame(frame) for frame in value[0]]}
            else:
                packed[key] = cpu_snapshot(value)
        return packed

    def _unpack_observation(self, observation):
        unpacked = {}
        for key, value in observation.items():
            if isinstance(value, dict) and set(value) == {"frames"}:
                frames = [self._get_frame(name) for name in value["frames"]]
                unpacked[key] = torch.stack(frames).unsqueeze(0)
            else:
                unpacked[key] = value
        return unpacked

    def append(self, transition):
        if self.directory is None:
            raise RuntimeError("Bind replay storage before collecting training experience")
        record = transition.snapshot()
        record["observation"] = self._pack_observation(record["observation"])
        record["next_observation"] = self._pack_observation(record["next_observation"])
        self.records.append(record)

    def sample(self, size, device):
        if not self.records:
            raise RuntimeError("Cannot sample an empty replay")
        indices = torch.randint(len(self.records), (size,), generator=self.generator).tolist()
        selected = [self.records[index] for index in indices]

        def observations(name):
            rows = [self._unpack_observation(row[name]) for row in selected]
            return {key: torch.cat([row[key] for row in rows]).to(device) for key in rows[0]}

        def contexts(name):
            return {
                key: torch.cat([row[name][key] for row in selected]).to(device)
                for key in selected[0][name]
            }

        return {
            "observation": observations("observation"),
            "next_observation": observations("next_observation"),
            "actions": torch.cat([row["actions"] for row in selected]).to(device),
            "rewards": torch.tensor(
                [row["reward"] for row in selected], dtype=torch.float32, device=device
            ),
            "terminated": torch.tensor(
                [row["terminated"] for row in selected], dtype=torch.bool, device=device
            ),
            "truncated": torch.tensor(
                [row["truncated"] for row in selected], dtype=torch.bool, device=device
            ),
            "steps": torch.tensor(
                [row["steps_executed"] for row in selected], dtype=torch.float32, device=device
            ),
            "context": contexts("context"),
            "next_context": contexts("next_context"),
        }

    def frame_references(self):
        return sorted(
            {
                digest
                for row in self.records
                for name in ("observation", "next_observation")
                for value in row[name].values()
                if isinstance(value, dict) and "frames" in value
                for digest in value["frames"]
            }
        )

    def state_dict(self):
        return {
            "format_version": 1,
            "capacity": self.capacity,
            "records": list(self.records),
            "rng": self.generator.get_state(),
        }

    def load_state_dict(self, state):
        if state["format_version"] != 1 or state["capacity"] != self.capacity:
            raise ValueError("Replay format/capacity changed on resume")
        self.records = deque(cpu_snapshot(state["records"]), maxlen=self.capacity)
        self.generator.set_state(state["rng"].cpu())
        if self.directory is None:
            raise RuntimeError("Bind the restored experiment before loading replay")
        missing = [
            name
            for name in self.frame_references()
            if not (self.directory / (name + ".pt")).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Replay recovery is missing {len(missing)} immutable frames")

    def save_manifest(self, directory):
        path = Path(directory) / "replay_manifest.json"
        path.write_text(json.dumps({"format_version": 1, "frames": self.frame_references()}) + "\n")

    def prune(self, experiment_root):
        protected = set(self.frame_references())
        for state in (Path(experiment_root) / "checkpoints").glob("*/training_state/state.pt"):
            if not state.parent.parent.name.isdigit():
                continue
            manifest = state.parent / "replay_manifest.json"
            if not manifest.is_file():
                raise RuntimeError("Refusing replay cleanup without a committed recovery manifest")
            protected.update(json.loads(manifest.read_text())["frames"])
        for path in self.directory.glob("*.pt"):
            if re.fullmatch(r"[a-f0-9]{64}", path.stem) and path.stem not in protected:
                path.unlink()
                self._verified_frames.pop(path.stem, None)
