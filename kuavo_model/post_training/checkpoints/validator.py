"""Linux-only callable checks: export structure, native replay and PPO ratio."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from ..common.normalizer import NativeProcessors
from ..common.optimization import rng_state, restore_rng


def validate_structure(adapter, path):
    path = Path(path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if config["type"] != adapter.spec.policy_type or config["n_action_steps"] != adapter.spec.n_action_steps:
        raise ValueError("Exported native policy type/action cadence changed")
    expected = adapter.get_native_policy().state_dict()
    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as archive:
        if set(archive.keys()) != set(expected):
            raise ValueError("Exported state_dict keys differ from the complete native policy")
        for name, tensor in expected.items():
            if tuple(archive.get_slice(name).get_shape()) != tuple(tensor.shape):
                raise ValueError(f"Exported tensor shape changed: {name}")
    # Processors were kept immutable throughout online training.
    for source in adapter.checkpoint.iterdir():
        if source.is_file() and "processor" in source.name:
            if not (path / source.name).is_file() or source.read_bytes() != (path / source.name).read_bytes():
                raise ValueError(f"Native processor state changed during export: {source.name}")


@torch.no_grad()
def validate_roundtrip(adapter, path, raw_history, atol=2e-5, rtol=2e-4):
    """Replay the same raw history through the unchanged native select_action API."""
    snapshot = rng_state()
    try:
        # Exercise the ORIGINAL deployment loader, including its processors.
        # This is a deployment API dependency, not an import of the offline RL
        # trainer. No ROS environment is constructed here.
        from kuavo_deploy.utils.policy_loader import load_native_policy_bundle

        native, preprocessor, postprocessor, _ = load_native_policy_bundle(
            path, adapter.device, strict=True
        )
        processors = NativeProcessors(
            native.config, path, adapter.device, pipelines=(preprocessor, postprocessor)
        )
        comparison_rng = rng_state()
        expected = adapter.sample_for_rollout(raw_history, deterministic=True).env_actions
        restore_rng(comparison_rng)
        native.reset()
        processors.reset()
        prepared = processors.prepare_history(raw_history)
        # Seed only the observation queues. The native select_action then creates
        # and consumes the action queue exactly as the existing evaluator does.
        if adapter.spec.policy_type == "diffusion":
            from collections import deque
            image_keys = adapter.spec.image_keys
            queues = native._queues
            for key in queues:
                if key == "action":
                    continue
                values = torch.stack([prepared[k] for k in image_keys], dim=-4) if key == "observation.images" else prepared[key]
                queues[key] = deque([values[:, t] for t in range(adapter.spec.n_obs_steps - 1)],
                                    maxlen=adapter.spec.n_obs_steps)
        last = {k: v[:, -1] for k, v in prepared.items()}
        actual = []
        for _ in range(adapter.spec.n_action_steps):
            actual.append(processors.to_environment(native.select_action(dict(last)).unsqueeze(1))[:, 0])
        actual = torch.stack(actual, dim=1).to(expected.device)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        return {"native_roundtrip": "passed", "max_action_error": float((actual - expected).abs().max())}
    finally:
        restore_rng(snapshot)
        adapter.reset_episode()
