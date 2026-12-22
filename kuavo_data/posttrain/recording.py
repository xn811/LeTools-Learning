"""Append one native ACT control transition at a time, without ROS dependencies."""

import json
import os
import time

import numpy as np

SCHEMA = "kuavo_masked_act_step_v1"
GRIPPERS = [7, 15]
CLEAN_STOPS = {"bag_clip_end", "operator_stop", "ros_stop", "max_steps", "env_terminated"}
OUTCOMES = {"success", "failure", "invalid"}


def replace_file(path, write):
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as stream:
        write(stream)
    os.replace(tmp, path)


def write_json(path, data):
    payload = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    replace_file(path, lambda stream: stream.write(payload))


def read_json(path):
    return json.loads(path.read_text())


def clock():
    return {"wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()}


def as_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def snapshot(observation, input_shapes):
    """Keep the original preprocessor input, in the unbatched layout."""
    result = {}
    for key, shape in input_shapes.items():
        value = as_numpy(observation[key])
        if value.shape != (1, *shape):
            raise ValueError(f"Unexpected batch shape for {key}: {value.shape}")
        value = value[0]
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite observation {key}")
        if key.startswith("observation.images."):
            if value.dtype == np.uint8:
                result[key] = value.copy()
                continue
            if value.min() < 0 or value.max() > 1:
                raise ValueError(f"Expected native RGB in [0, 1]: {key}")
            pixels = np.rint(value * 255).astype(np.uint8)
            if np.array_equal(pixels.astype(np.float32) / 255, value):
                result[key] = pixels
                continue
        result[key] = value.copy()
    return result


def vector(value, size):
    value = np.asarray(value)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"Expected {size} finite action coordinates")
    return value


class EpisodeRecorder:
    def __init__(self, folder):
        self.folder = folder
        self.steps = 0
        self.started = clock()
        self.pending_command = None
        self.stage = "initialization"

    def begin(self, observation, metadata):
        write_json(self.folder / "metadata.json", {"schema": SCHEMA, **metadata})
        self._save("observation_00000000.npz", observation)

    def _save(self, filename, data):
        # Uncompressed arrays avoid JPEG loss and a compression stall in the control loop.
        replace_file(self.folder / filename, lambda stream: np.savez(stream, **data))

    def step(self, observation, arrays, details):
        self._save(
            f"step_{self.steps:08d}.npz",
            {
                **arrays,
                **{f"next.{key}": value for key, value in observation.items()},
                "metadata": json.dumps({"index": self.steps, **details}, allow_nan=False),
            },
        )
        self.steps += 1
        self.pending_command = None

    def finish(self, reason, error=None):
        write_json(
            self.folder / "capture.json",
            {
                "schema": SCHEMA,
                "completed_steps": self.steps,
                "stop_reason": reason,
                "stage": self.stage,
                "started": self.started,
                "ended": clock(),
                "error": error,
                "unfinished_step": self.pending_command,
            },
        )


def eligible(folder, capture, return_code):
    steps = capture["completed_steps"]
    return (
        return_code == 0
        and capture.get("schema") == SCHEMA
        and not capture.get("error")
        and capture.get("unfinished_step") is None
        and capture.get("stop_reason") in CLEAN_STOPS
        and steps > 0
        and (folder / "metadata.json").is_file()
        and (folder / "observation_00000000.npz").is_file()
        and (folder / f"step_{steps - 1:08d}.npz").is_file()
    )


def finalize(folder, outcome, return_code):
    if outcome not in OUTCOMES:
        raise ValueError(f"Unknown human label: {outcome}")
    capture_path = folder / "capture.json"
    if not capture_path.is_file():
        write_json(
            capture_path,
            {
                "schema": SCHEMA,
                "stop_reason": "child_exited_without_finalizing",
                "completed_steps": sum(1 for _ in folder.glob("step_*.npz")),
            },
        )
    capture = read_json(capture_path)
    usable = outcome != "invalid" and eligible(folder, capture, return_code)
    write_json(
        folder / "episode.json",
        {
            **capture,
            "human_outcome": outcome,
            "trainable": usable,
            "terminal_step": capture["completed_steps"] - 1 if usable else None,
            "terminal_reward": int(outcome == "success") if usable else None,
            "child_return_code": return_code,
            "labeled": clock(),
        },
    )
    destination = folder.with_name(folder.name.removeprefix(".pending_"))
    folder.rename(destination)
    return destination
