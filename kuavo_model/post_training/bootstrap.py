"""Resolve an installed LeTools checkout while this additive tree is separate."""

from __future__ import annotations

import os
from pathlib import Path
import sys


def configure_source_repo(explicit: str | None = None) -> Path:
    selected = explicit or os.environ.get("LETOOLS_SOURCE_REPO")
    candidates = [Path(selected).expanduser()] if selected else list(Path(__file__).resolve().parents)
    root = next((p.resolve() for p in candidates
                 if (p / "kuavo_deploy/config.py").is_file()
                 and (p / "third_party").is_dir()), None)
    if root is None:
        raise FileNotFoundError("Set --source-repo or LETOOLS_SOURCE_REPO to the original LeTools checkout")
    lerobot = root / "third_party/lerobot/src"
    if not (lerobot / "lerobot").is_dir():
        raise FileNotFoundError(
            f"Missing {lerobot / 'lerobot'}. On Linux run: "
            "git submodule update --init third_party/lerobot"
        )
    # The entry script imports this overlay as top-level `post_training`.
    # Do not add an overlay kuavo_model/__init__.py or shadow existing packages.
    for path in (root, lerobot):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    return root
