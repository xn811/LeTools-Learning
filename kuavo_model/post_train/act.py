from __future__ import annotations

from pathlib import Path

import torch
from kuavo_deploy.utils.policy_loader import resolve_pretrained_model_dir
from lerobot.configs import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE
from torch import nn
from torchvision.ops.misc import FrozenBatchNorm2d


def _trainable_affine(backbone: nn.Module) -> None:
    """Keep torchvision's fixed statistics and its native checkpoint keys."""
    for layer in backbone.modules():
        if isinstance(layer, FrozenBatchNorm2d):
            for name in ("weight", "bias"):
                value = getattr(layer, name)
                delattr(layer, name)
                layer.register_parameter(name, nn.Parameter(value.clone()))


ACT_ENSEMBLE = "act.temporal_ensemble"


def validate_ensemble_context(context, shape: tuple[int, int]) -> None:
    if (
        not isinstance(context, torch.Tensor)
        or tuple(context.shape) != shape
        or context.dtype != torch.float32
        or not torch.isfinite(context).all()
    ):
        raise ValueError(f"Expected finite ACT temporal history with shape {shape}")
    counts = context[:, -1]
    if (
        not counts.equal(counts.round())
        or (counts < 0).any()
        or (counts > shape[0]).any()
    ):
        raise ValueError("Invalid ACT temporal history counts")


def ensemble_features(batch: dict, history_steps: int) -> list[torch.Tensor]:
    if not history_steps:
        return []
    history = batch[ACT_ENSEMBLE]
    return [
        history[..., :-1].flatten(start_dim=1),
        history[..., -1] / history_steps,
    ]


class NativeACT(nn.Module):
    def __init__(self, checkpoint: Path, device: str):
        super().__init__()
        self.bundle = resolve_pretrained_model_dir(checkpoint)
        cfg = PreTrainedConfig.from_pretrained(self.bundle, device=device)
        if (
            cfg.type != "act"
            or cfg.use_peft
            or not (self.bundle / "model.safetensors").is_file()
        ):
            raise ValueError("post_train requires a full native LeRobot ACT checkpoint")
        if cfg.temporal_ensemble_coeff is not None and cfg.n_action_steps != 1:
            raise ValueError("ACT temporal ensembling requires n_action_steps=1")
        if not 1 <= cfg.n_action_steps <= cfg.chunk_size:
            raise ValueError("ACT n_action_steps must fit its chunk_size")
        # A full checkpoint already contains the ResNet weights.
        cfg.pretrained_backbone_weights = None
        self.native = ACTPolicy.from_pretrained(self.bundle, config=cfg, strict=True)
        self.preprocess, self.postprocess = make_pre_post_processors(
            cfg,
            pretrained_path=str(self.bundle),
            preprocessor_overrides={
                "device_processor": {"device": cfg.device},
                "normalizer_processor": {"device": cfg.device},
            },
            postprocessor_overrides={
                "device_processor": {"device": "cpu"},
                "unnormalizer_processor": {"device": cfg.device},
            },
        )
        if not cfg.image_features or not cfg.robot_state_feature:
            raise ValueError("Kuavo ACT requires image and robot state features")
        self.action_dim = cfg.action_feature.shape[0]
        self.exec_steps = cfg.n_action_steps
        self.images = tuple(cfg.image_features)
        self.native.requires_grad_(True)
        for name, parameter in self.native.model.named_parameters():
            if name.startswith("vae_encoder"):
                parameter.requires_grad_(False)
        _trainable_affine(self.native.model.backbone)
        self.eval()

    @property
    def ensemble_shape(self) -> tuple[int, int]:
        cfg = self.native.config
        pending = cfg.chunk_size - 1 if cfg.temporal_ensemble_coeff is not None else 0
        return pending, self.action_dim + 1

    def snapshot(self, observation: dict) -> dict[str, torch.Tensor]:
        result = {}
        for name, feature in self.native.config.input_features.items():
            value = torch.as_tensor(observation[name]).detach().cpu()
            shape = tuple(feature.shape)
            if value.shape == (1, *shape):
                value = value.squeeze(0)
            if value.shape != shape or not torch.isfinite(value).all():
                raise ValueError(
                    f"Invalid observation {name}: expected {shape}, got {tuple(value.shape)}"
                )
            if name in self.images and value.dtype != torch.uint8:
                # The ROS RGB path produces byte-valued pixels divided by 255.
                pixels = (value * 255).round()
                if (
                    0 <= pixels.min()
                    and pixels.max() <= 255
                    and torch.equal(pixels.float() / 255, value)
                ):
                    value = pixels.to(torch.uint8)
            result[name] = value.clone()
        if self.ensemble_shape[0]:
            ensemble = self.native.temporal_ensembler
            if ensemble.ensembled_actions is None:
                context = torch.zeros(self.ensemble_shape, dtype=torch.float32)
            else:
                context = (
                    torch.cat(
                        (
                            ensemble.ensembled_actions[0],
                            ensemble.ensembled_actions_count,
                        ),
                        dim=-1,
                    )
                    .detach()
                    .cpu()
                    .float()
                )
            result[ACT_ENSEMBLE] = context
        return result

    def prepare(self, observations: list[dict]) -> dict:
        batch = {}
        for name in self.native.config.input_features:
            values = [observation[name] for observation in observations]
            if name in self.images:
                values = [
                    value.float() / 255 if value.dtype == torch.uint8 else value
                    for value in values
                ]
            batch[name] = torch.stack(values)
        processed = self.preprocess(batch)
        batch = {name: processed[name] for name in self.native.config.input_features}
        if self.ensemble_shape[0]:
            batch[ACT_ENSEMBLE] = torch.stack(
                [observation[ACT_ENSEMBLE] for observation in observations]
            ).to(batch[OBS_STATE].device)
        return batch

    def reset_episode(self) -> None:
        self.native.reset()

    def predict_chunk(self, batch: dict) -> torch.Tensor:
        # The eval path uses z=0 and disables dropout while retaining autograd.
        self.native.eval()
        inputs = {**batch, OBS_IMAGES: [batch[name] for name in self.images]}
        return self.native.model(inputs)[0]

    def action_mean(self, batch: dict) -> torch.Tensor:
        mean = self.predict_chunk(batch)[:, : self.exec_steps].float()
        if not self.ensemble_shape[0]:
            return mean
        history = batch[ACT_ENSEMBLE][:, :1].to(mean)
        previous, count = history[..., :-1], history[..., -1:].long()
        ensemble = self.native.temporal_ensembler
        weights = ensemble.ensemble_weights.to(mean)
        cumulative = ensemble.ensemble_weights_cumsum.to(mean)
        previous_weight = torch.where(
            count > 0, cumulative[(count - 1).clamp_min(0)], 0.0
        )
        return (previous * previous_weight + mean * weights[count]) / cumulative[count]

    @torch.no_grad()
    def rollout_mean(self, batch: dict) -> torch.Tensor:
        if not self.ensemble_shape[0]:
            return self.action_mean(batch)
        chunk = self.predict_chunk(batch)
        return self.native.temporal_ensembler.update(chunk).unsqueeze(1).float()

    @torch.no_grad()
    def deterministic_action(self, observation: dict):
        batch = self.prepare([observation])
        if self.native.config.temporal_ensemble_coeff is None:
            mean = self.action_mean(batch)
        else:
            mean = self.native.select_action(batch).unsqueeze(1)
        return self.postprocess(mean).squeeze(0).detach().cpu().numpy()

    def export(self, directory: Path) -> None:
        self.native.save_pretrained(directory)
        self.preprocess.save_pretrained(directory)
        self.postprocess.save_pretrained(directory)
