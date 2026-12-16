from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Normal
from torchvision.ops.misc import FrozenBatchNorm2d

from lerobot.configs import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE
from kuavo_deploy.utils.policy_loader import resolve_pretrained_model_dir


def _trainable_affine(backbone: nn.Module) -> None:
    """Keep torchvision's fixed statistics and its native checkpoint keys."""
    for layer in backbone.modules():
        if isinstance(layer, FrozenBatchNorm2d):
            for name in ("weight", "bias"):
                value = getattr(layer, name)
                delattr(layer, name)
                layer.register_parameter(name, nn.Parameter(value.clone()))


class ACTActor(nn.Module):
    def __init__(self, checkpoint: Path, device: str, initial_std: float):
        super().__init__()
        self.bundle = resolve_pretrained_model_dir(checkpoint)
        cfg = PreTrainedConfig.from_pretrained(self.bundle, device=device)
        if (
            cfg.type != "act"
            or cfg.use_peft
            or not (self.bundle / "model.safetensors").is_file()
        ):
            raise ValueError("post_train requires a full native LeRobot ACT checkpoint")
        if cfg.temporal_ensemble_coeff is not None:
            raise ValueError(
                "ACT PPO requires the LeTools default temporal_ensemble_coeff=null "
                "to compute log-probabilities for the executed action chunk"
            )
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
        self.log_std = nn.Parameter(
            torch.full((self.action_dim,), initial_std, device=cfg.device).log()
        )
        self.native.requires_grad_(True)
        for name, parameter in self.native.model.named_parameters():
            if name.startswith("vae_encoder"):
                parameter.requires_grad_(False)
        _trainable_affine(self.native.model.backbone)
        self.eval()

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
        return result

    def prepare(self, observations: list[dict]) -> dict:
        batch = {}
        for name in observations[0]:
            values = [observation[name] for observation in observations]
            if name in self.images:
                values = [
                    value.float() / 255 if value.dtype == torch.uint8 else value
                    for value in values
                ]
            batch[name] = torch.stack(values)
        processed = self.preprocess(batch)
        return {name: processed[name] for name in self.native.config.input_features}

    def distribution(self, batch: dict) -> Normal:
        # The eval path uses z=0 and disables dropout. It still supports autograd.
        self.native.eval()
        inputs = {**batch, OBS_IMAGES: [batch[name] for name in self.images]}
        mean = self.native.model(inputs)[0][:, : self.exec_steps].float()
        return Normal(mean, self._action_std())

    def _action_std(self) -> torch.Tensor:
        return self.log_std.clamp(-6.0, 0.0).exp()

    @torch.no_grad()
    def action_entropy(self) -> float:
        """Joint entropy of one normalized action vector."""
        scale = self._action_std()
        return Normal(torch.zeros_like(scale), scale).entropy().sum().item()

    @torch.no_grad()
    def sample(self, observation: dict, deterministic: bool = False):
        distribution = self.distribution(self.prepare([observation]))
        action = distribution.mean if deterministic else distribution.sample()
        old_logprob = distribution.log_prob(action).sum(-1)
        physical = self.postprocess(action).squeeze(0).detach().cpu().numpy()
        return physical, action[0].cpu(), old_logprob[0].cpu()

    def evaluate_actions(
        self, batch: dict, actions: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        distribution = self.distribution(batch)
        per_step = distribution.log_prob(actions).sum(-1)
        return per_step.masked_fill(~mask, 0).sum(-1)

    def export(self, directory: Path) -> None:
        self.native.save_pretrained(directory)
        self.preprocess.save_pretrained(directory)
        self.postprocess.save_pretrained(directory)


class ACTValue(nn.Module):
    """Independent critic initialized from the ACT visual backbone."""

    def __init__(self, actor: ACTActor):
        super().__init__()
        self.images = actor.images
        self.backbone = deepcopy(actor.native.model.backbone).requires_grad_(True)
        visual_size = actor.native.model.encoder_img_feat_input_proj.in_channels
        state_size = actor.native.config.robot_state_feature.shape[0]
        self.head = nn.Sequential(
            nn.Linear(visual_size * len(self.images) + state_size, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.to(actor.log_std.device)

    def forward(self, batch: dict) -> torch.Tensor:
        visual = [
            self.backbone(batch[name])["feature_map"].mean(dim=(-2, -1))
            for name in self.images
        ]
        return self.head(torch.cat([*visual, batch[OBS_STATE]], dim=-1)).squeeze(-1)
