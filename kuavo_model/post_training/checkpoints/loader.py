"""Load a complete native Diffusion bundle without importing the BPPO bridge."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path


def checkpoint_update_index(path):
    """Optional exported PPO provenance; never infer update numbers from folder names."""
    metadata = Path(path) / "post_training_metadata.json"
    try:
        if not metadata.is_file():
            return None
        update = json.loads(metadata.read_text(encoding="utf-8"))["update_index"]
        if type(update) is not int or update < 0:
            raise ValueError("update_index must be a nonnegative integer")
        return update
    except (OSError, ValueError, KeyError, TypeError) as error:
        logging.getLogger("post_training").warning("Cannot read optional checkpoint provenance %s: %s", metadata, error)
        return None


def resolve_checkpoint(path) -> Path:
    path = Path(path).expanduser().resolve()

    def valid(candidate):
        return (candidate / "config.json").is_file() and (candidate / "model.safetensors").is_file()

    for candidate in (path, path / "pretrained_model", path / "checkpoints/last/pretrained_model"):
        if valid(candidate):
            return candidate.resolve()
    if (path / "checkpoints").is_dir():
        candidates = sorted((p for p in (path / "checkpoints").iterdir()
                             if p.name.isdigit() and valid(p / "pretrained_model")),
                            key=lambda p: int(p.name))
        if candidates:
            return (candidates[-1] / "pretrained_model").resolve()
    raise FileNotFoundError(f"Expected a full native config.json + model.safetensors bundle: {path}")


def fingerprint(path: Path) -> dict:
    hashes = {}
    files = [path / "config.json", path / "model.safetensors"]
    files += sorted(p for p in path.iterdir() if p.is_file() and "processor" in p.name)
    for file in files:
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes[file.name] = digest.hexdigest()
    return hashes


def load_native_policy(path, expected_type, device, n_action_steps=None):
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class

    checkpoint = resolve_checkpoint(path)
    source_config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if source_config.get("type") != expected_type:
        raise ValueError(f"Requested {expected_type}, checkpoint contains {source_config.get('type')}")
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(f"Native processor bundle is incomplete: {checkpoint / name}")
    # Import the concrete policy/config before deserializing the registered type.
    policy_class = get_policy_class(expected_type)
    config = PreTrainedConfig.from_pretrained(str(checkpoint), local_files_only=True)
    if getattr(config, "use_peft", False):
        raise ValueError("v1 expects merged full native weights, not a PEFT adapter")
    config.device = str(device)
    if hasattr(config, "compile_model"):
        config.compile_model = False
    # Full checkpoint weights replace the backbone; do not fetch ImageNet weights.
    if hasattr(config, "pretrained_backbone_weights"):
        config.pretrained_backbone_weights = None
    if n_action_steps is not None:
        config.n_action_steps = int(n_action_steps)
    if getattr(config, "temporal_ensemble_coeff", None) is not None:
        raise ValueError("v1 implements sequential action queues; temporal ensemble requires a separate likelihood model")
    if getattr(config, "env_state_feature", None) is not None:
        raise ValueError("This adapter provides RGB and robot state only; environment-state inputs cannot be fabricated")
    policy = policy_class.from_pretrained(
        str(checkpoint), config=config, strict=True, local_files_only=True
    )
    policy.eval().to(device)
    policy.reset()
    return policy, checkpoint, source_config
