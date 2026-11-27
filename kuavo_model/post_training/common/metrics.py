"""Immediately flushed JSONL events, including invalid/interrupted episodes."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import time


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return _jsonable(value.item())
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class MetricLogger:
    def __init__(self, run_dir):
        self.path = Path(run_dir) / "metrics.jsonl"
        self.started = time.monotonic()
        self.log = logging.getLogger("post_training")

    def record(self, event, **metrics):
        row = {"event": event, "elapsed_seconds": time.monotonic() - self.started, **metrics}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_jsonable(row), ensure_ascii=False, allow_nan=False) + "\n")
        self.log.info("%s %s", event, _jsonable(metrics))
