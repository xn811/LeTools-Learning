"""The raw-state mask shared by conversion, training and deployment."""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ObservationMask:
    indices: tuple[int, ...] = (15,)
    fill_value: float = 0.0
    feature: str = "observation.state"
    stage: str = "before_normalization"
    version: int = 1

    def __post_init__(self):
        if self.feature != "observation.state" or self.stage != "before_normalization":
            raise ValueError("The masked dataset uses observation.state before normalization")
        if self.version != 1 or not math.isfinite(self.fill_value):
            raise ValueError("Invalid observation mask version or fill value")
        if not self.indices or len(set(self.indices)) != len(self.indices):
            raise ValueError("Mask indices must be nonempty and unique")
        if any(type(index) is not int or index < 0 for index in self.indices):
            raise ValueError("Mask indices must be nonnegative integers")

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("Missing observation_mask metadata")
        values = dict(values)
        values["indices"] = tuple(values.get("indices", (15,)))
        return cls(**values)

    def to_dict(self):
        values = asdict(self)
        values["indices"] = list(self.indices)
        return values

    def validate_dimension(self, dimension):
        if any(index >= dimension for index in self.indices):
            raise ValueError(f"Mask {self.indices} exceeds state dimension {dimension}")

    def apply(self, state):
        """Return a masked copy, preserving the original feedback and action labels."""
        self.validate_dimension(state.shape[-1])
        result = state.clone() if hasattr(state, "clone") else state.copy()
        result[..., list(self.indices)] = self.fill_value
        return result


def mask_from_info(info):
    mask = ObservationMask.from_dict(info.get("observation_mask"))
    shape = info["features"][mask.feature]["shape"]
    mask.validate_dimension(shape[-1])
    return mask
