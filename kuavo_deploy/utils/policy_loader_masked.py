"""Use the native deployment loader with the saved right-hand observation mask."""

import json
from pathlib import Path

from kuavo_deploy.utils import policy_loader
from kuavo_masked.common.mask_contract import ObservationMask
from kuavo_masked.common.state_mask_processor import checkpoint_mask, validate_mask


def validate_checkpoint(pretrained_path: str | Path, policy_type: str) -> Path:
    if policy_type == "client":
        raise ValueError("Masked deployment requires a local checkpoint to verify its observation mask")
    if not pretrained_path:
        raise ValueError("Set inference.pretrained_path to a masked checkpoint")

    directory = policy_loader.resolve_pretrained_model_dir(pretrained_path)
    if checkpoint_mask(directory) != ObservationMask():
        raise ValueError("Expected observation.state[15] = 0 before normalization")

    model_config = json.loads((directory / "config.json").read_text())
    if policy_type and model_config["type"] != policy_type:
        raise ValueError(f"Expected {policy_type} checkpoint, got {model_config['type']}")
    state = model_config["input_features"].get("observation.state", {})
    action = model_config["output_features"].get("action", {})
    if state.get("shape") != [16] or action.get("shape") != [16]:
        raise ValueError("Expected 16-D bimanual Base observation.state and action")

    pipeline = json.loads((directory / "policy_preprocessor.json").read_text())
    names = [step.get("registry_name") or step.get("class", "").split(".")[-1] for step in pipeline["steps"]]
    mask_index = names.index("kuavo_masked_raw_state_v1")
    if any(name in {"normalizer_processor", "NormalizerProcessorStep"} for name in names[:mask_index]):
        raise ValueError("The mask must precede observation normalization")
    return directory


def load_native_policy_bundle(pretrained_path, device, *, policy_type, strict=True):
    directory = validate_checkpoint(pretrained_path, policy_type)
    bundle = policy_loader.load_native_policy_bundle(directory, device, strict=strict)
    validate_mask(bundle[1], ObservationMask())
    return bundle
