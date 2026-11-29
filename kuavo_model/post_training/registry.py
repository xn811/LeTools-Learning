"""Diffusion PPO and frozen-base residual SAC construction."""

from copy import deepcopy
from pathlib import Path


def validate_selection(cfg):
    if cfg["policy"]["type"] != "diffusion":
        raise ValueError("Post-training requires policy.type: diffusion")
    selection = (cfg["rl"]["algorithm"], cfg["rl"]["residual_rl"])
    if type(selection[1]) is not bool or selection not in (("ppo", False), ("sac", True)):
        raise ValueError("Use PPO with residual_rl: false or SAC with residual_rl: true")


def create_policy_and_objective(cfg):
    validate_selection(cfg)
    algorithm, residual = cfg["rl"]["algorithm"], cfg["rl"]["residual_rl"]
    family = cfg["policy"]["type"]
    exported = Path(cfg["policy"]["pretrained_path"] or ".")
    restored = None
    if (exported / "policy_bundle.json").is_file():
        from .checkpoints.bundle import load_adapter_bundle, read_manifest
        manifest = read_manifest(exported)
        saved = manifest["actor_config"]
        if (saved["policy"]["type"] != family or saved["rl"]["algorithm"] != algorithm
                or saved["rl"]["residual_rl"] != residual):
            raise ValueError("Exported policy selectors differ from the requested configuration")
        if saved["environment"]["control_hz"] != cfg["environment"]["control_hz"]:
            raise ValueError("Exported control frequency changed")
        if residual and saved["residual"] != cfg["residual"]:
            raise ValueError("Use the exported residual scale, bounds and network configuration")
        restored = load_adapter_bundle(exported, cfg["runtime"]["device"])
    base_cfg = deepcopy(cfg)
    if residual or algorithm == "sac":
        base_cfg["ppo"]["reference_coef"] = 0.0
    if restored is not None:
        adapter = restored
    else:
        from .policies.diffusion.adapter import DiffusionAdapter
        adapter = DiffusionAdapter(base_cfg)
    if residual and restored is None:
        from .residual.adapter import ResidualAdapter
        adapter = ResidualAdapter(adapter, cfg)
    if algorithm == "sac":
        from .algorithms.sac.residual_sac import create_objective
        return adapter, create_objective(adapter, cfg["sac"])
    if algorithm != "ppo" or cfg["rl"]["advantage"] != "gae":
        raise ValueError("PPO requires online GAE")
    from .algorithms.ppo.diffusion_ppo import DiffusionPPO
    objective = DiffusionPPO()
    if not adapter.capabilities.denoising_step_log_prob:
        raise TypeError("Diffusion PPO requires denoising-step likelihoods")
    if cfg["ppo"]["entropy_coef"] > 0 and not adapter.capabilities.trainable_entropy:
        raise ValueError("Native fixed-variance DDPM has no trainable entropy; set entropy_coef=0")
    if not adapter.capabilities.native_checkpoint_export:
        raise TypeError("The selected actor cannot be exported for the original deployment path")
    return adapter, objective
