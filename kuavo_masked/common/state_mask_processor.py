"""Serializable observation mask, used only by the isolated masked entry points."""

import json
from dataclasses import dataclass
from pathlib import Path

from lerobot.processor import (
    NormalizerProcessorStep,
    ObservationProcessorStep,
    ProcessorStepRegistry,
)

from .mask_contract import ObservationMask


@ProcessorStepRegistry.register(name="kuavo_masked_raw_state_v1")
@dataclass
class StateMaskProcessorStep(ObservationProcessorStep):
    contract: dict

    def __post_init__(self):
        self.mask = ObservationMask.from_dict(self.contract)

    def observation(self, observation):
        observation[self.mask.feature] = self.mask.apply(observation[self.mask.feature])
        return observation

    def get_config(self):
        return {"contract": self.mask.to_dict()}

    def transform_features(self, features):
        return features


def attach_mask(preprocessor, mask):
    existing = [step for step in preprocessor.steps if isinstance(step, StateMaskProcessorStep)]
    if existing:
        validate_mask(preprocessor, mask)
    else:
        # Mask the physical value before any normalization or policy-specific packing.
        preprocessor.steps.insert(0, StateMaskProcessorStep(mask.to_dict()))
    return preprocessor


def validate_mask(preprocessor, expected=None):
    positions = [
        index for index, step in enumerate(preprocessor.steps) if isinstance(step, StateMaskProcessorStep)
    ]
    if len(positions) != 1:
        raise ValueError("A masked checkpoint must contain exactly one state-mask processor")
    index = positions[0]
    mask = preprocessor.steps[index].mask
    if expected is not None and mask != expected:
        raise ValueError("Dataset and checkpoint observation masks differ")
    if any(isinstance(step, NormalizerProcessorStep) for step in preprocessor.steps[:index]):
        raise ValueError("The raw-state mask must run before normalization")
    return mask


def checkpoint_mask(pretrained_dir):
    path = Path(pretrained_dir) / "policy_preprocessor.json"
    data = json.loads(path.read_text())
    entries = [step for step in data["steps"] if step.get("registry_name") == "kuavo_masked_raw_state_v1"]
    if len(entries) != 1:
        raise ValueError(f"Expected a masked checkpoint with a saved mask processor: {path}")
    return ObservationMask.from_dict(entries[0]["config"]["contract"])
