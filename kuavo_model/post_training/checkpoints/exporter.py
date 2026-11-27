"""Atomic native checkpoint export, with no RL-only state in model.safetensors."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import shutil
import uuid

import torch
from safetensors.torch import save_file

from ..common.metrics import write_json


def export_native_checkpoint(adapter, destination, metadata):
    output = Path(destination).expanduser().resolve()
    if output == adapter.checkpoint or adapter.checkpoint in output.parents:
        raise ValueError("Export destination cannot be inside the source checkpoint bundle")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an exported checkpoint: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp_" + uuid.uuid4().hex[:10])
    try:
        shutil.copytree(adapter.checkpoint, temporary)
        native = adapter.get_native_policy()
        weights = {k: v.detach().cpu().contiguous().clone() for k, v in native.state_dict().items()}
        save_file(weights, str(temporary / "model.safetensors"), metadata={"format": "pt"})
        config = deepcopy(adapter.source_config)
        config["n_action_steps"] = adapter.spec.n_action_steps
        if "compile_model" in config:
            config["compile_model"] = False
        write_json(temporary / "config.json", config)
        write_json(temporary / "post_training_metadata.json", {
            **metadata, "source_checkpoint": str(adapter.checkpoint),
            "action_spec": asdict(adapter.spec), "capabilities": asdict(adapter.capabilities),
            "deployment": "native stochastic DDPM",
        })
        temporary.rename(output)
    except BaseException:
        # Only clean a uniquely named directory created by this export.
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return output


def save_training_state(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp_" + uuid.uuid4().hex[:10])
    try:
        torch.save(payload, temporary)
        temporary.rename(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def update_last_pointer(checkpoints_dir, checkpoint_dir):
    directory = Path(checkpoints_dir)
    temporary = directory / (".last_" + uuid.uuid4().hex[:10])
    temporary.symlink_to(Path(checkpoint_dir).name, target_is_directory=True)
    temporary.replace(directory / "last")
