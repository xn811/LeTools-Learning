"""Lazy format dispatch. Native export/validation and residual SAC are independent."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

import torch
from safetensors.torch import load_file, save_file

from .exporter import export_native_checkpoint
from .loader import fingerprint
from .validator import validate_roundtrip, validate_structure
from ..common.metrics import write_json
from ..common.optimization import restore_rng, rng_state


KINDS = {"residual"}
MANIFEST = "policy_bundle.json"


def _weight_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path):
    value = json.loads((Path(path) / MANIFEST).read_text())
    if value.get("format_version") != 1 or value.get("kind") not in KINDS:
        raise ValueError("Unsupported composite policy artifact")
    from ..registry import validate_selection

    validate_selection(value["actor_config"])
    if not value["actor_config"]["rl"]["residual_rl"]:
        raise ValueError("A residual artifact must select residual SAC")
    if Path(value["base"]).is_absolute():
        raise ValueError("Composite base reference must be relative to the artifact")
    if value.get("weights") != "actor.safetensors":
        raise ValueError("Unexpected composite actor weights path")
    return value


def _base_asset(adapter, assets):
    assets = Path(assets)
    assets.mkdir(parents=True, exist_ok=True)
    expected = fingerprint(adapter.checkpoint)
    identity = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
    base = assets / ("base_" + identity)
    if not base.exists():
        temporary = assets / (".base_" + uuid.uuid4().hex)
        try:
            shutil.copytree(adapter.checkpoint, temporary)
            if fingerprint(temporary) != expected:
                raise RuntimeError("Base changed while creating its immutable shared asset")
            temporary.rename(base)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    if fingerprint(base) != expected:
        raise RuntimeError("Shared base artifact fingerprint changed")
    return base, expected


def export_composite(adapter, destination, metadata, assets, *, expected_kind):
    if adapter.bundle_kind != expected_kind:
        raise TypeError("Incorrect policy export backend")
    output = Path(destination)
    if output.exists():
        raise FileExistsError(output)
    base, base_hash = _base_asset(adapter, assets)
    output.mkdir(parents=True)
    state = (
        adapter.learning_state_dict()
        if hasattr(adapter, "learning_state_dict")
        else adapter.state_dict()
    )
    save_file(
        {key: value.detach().cpu().contiguous().clone() for key, value in state.items()},
        str(output / "actor.safetensors"),
    )
    cfg = adapter.settings
    policy = {key: value for key, value in cfg["policy"].items() if key != "pretrained_path"}
    actor_config = {
        "policy": policy,
        "rl": cfg["rl"],
        "residual": cfg["residual"],
        "sac": cfg["sac"],
        "ppo": cfg["ppo"],
        "environment": {"control_hz": cfg["environment"]["control_hz"]},
    }
    write_json(
        output / MANIFEST,
        {
            "format_version": 1,
            "kind": adapter.bundle_kind,
            "base": os.path.relpath(base, output),
            "base_fingerprint": base_hash,
            "weights": "actor.safetensors",
            "weights_sha256": _weight_hash(output / "actor.safetensors"),
            "actor_config": actor_config,
            "action_spec": asdict(adapter.spec),
            "entropy_kind": getattr(adapter, "entropy_kind", None),
        },
    )
    write_json(
        output / "post_training_metadata.json",
        {
            **metadata,
            "deployment": adapter.bundle_kind,
            "action_spec": asdict(adapter.spec),
            "capabilities": asdict(adapter.capabilities),
            "base_fingerprint": base_hash,
        },
    )
    return output


def load_composite(path, device, *, expected_kind):
    from ..config import DEFAULTS, _merge_known
    from ..registry import create_policy_and_objective

    path = Path(path).resolve(strict=True)
    manifest = read_manifest(path)
    if manifest["kind"] != expected_kind:
        raise ValueError("Policy artifact kind differs from its selected loader")
    base = (path / manifest["base"]).resolve(strict=True)
    if fingerprint(base) != manifest["base_fingerprint"]:
        raise ValueError("Composite base checkpoint changed")
    if _weight_hash(path / "actor.safetensors") != manifest["weights_sha256"]:
        raise ValueError("Composite actor weight checksum mismatch")
    cfg = _merge_known(DEFAULTS, manifest["actor_config"])
    cfg["policy"]["pretrained_path"] = str(base)
    cfg["runtime"]["device"] = str(device)
    adapter, _ = create_policy_and_objective(cfg)
    # JSON serializes tuple camera keys as lists.
    if (
        adapter.bundle_kind != expected_kind
        or json.loads(json.dumps(asdict(adapter.spec))) != manifest["action_spec"]
    ):
        raise ValueError("Composite action specification changed")
    state = load_file(str(path / "actor.safetensors"), device=str(device))
    if hasattr(adapter, "load_learning_state_dict"):
        adapter.load_learning_state_dict(state)
    else:
        adapter.load_state_dict(state, strict=True)
    adapter.after_actor_update()
    adapter.eval()
    return adapter


def load_adapter_bundle(path, device):
    from ..residual.serialization import load

    return load(path, device)


def load_deployment_bundle(path, device):
    from ..common.deployment import ChunkDeploymentPolicy, identity

    path = Path(path).resolve(strict=True)
    adapter = load_adapter_bundle(path, device)
    policy = ChunkDeploymentPolicy(adapter).eval()
    return policy, identity, identity, path


def validate_composite(adapter, output, observation, *, deployment_loader=None):
    snapshot = rng_state()
    try:
        if deployment_loader is None:
            from kuavo_deploy.utils.policy_loader_residual import load_residual_policy_bundle

            deployment_loader = load_residual_policy_bundle
        policy, preprocessor, postprocessor, _ = deployment_loader(output, adapter.device)
        restore_rng(snapshot)
        expected = adapter.sample_for_rollout(observation, deterministic=True).env_actions
        restore_rng(snapshot)
        policy.seed_history(observation)
        last = {key: value[:, -1] for key, value in observation.items()}
        actual = torch.stack(
            [
                postprocessor(policy.select_action(preprocessor(last)))
                for _ in range(adapter.spec.n_action_steps)
            ],
            dim=1,
        ).to(expected.device)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
        return {
            "deployment_roundtrip": "passed",
            "bundle_kind": adapter.bundle_kind,
            "max_action_error": float((actual - expected).abs().max()),
        }
    finally:
        restore_rng(snapshot)
        adapter.reset_episode()


def export_and_validate(adapter, output, metadata, observation, assets):
    kind = getattr(adapter, "bundle_kind", None)
    if kind == "residual":
        from ..residual.serialization import export
    elif kind is None:
        bundle = export_native_checkpoint(adapter, output, metadata)
        validate_structure(adapter, bundle)
        return bundle, validate_roundtrip(adapter, bundle, observation)
    else:
        raise ValueError(f"Unsupported composite policy kind: {kind}")
    bundle = export(adapter, output, metadata, assets)
    return bundle, validate_composite(adapter, bundle, observation)


def committed_bundle_valid(path, validation):
    path = Path(path)
    if (path / MANIFEST).is_file():
        manifest = read_manifest(path)
        base = (path / manifest["base"]).resolve()
        return (
            validation.get("deployment_roundtrip") == "passed"
            and validation.get("bundle_kind") == manifest["kind"]
            and (base / "model.safetensors").is_file()
            and (path / manifest["weights"]).is_file()
        )
    return validation.get("native_roundtrip") == "passed" and (path / "model.safetensors").is_file()


def materialize_bundle(source, destination):
    """Create a standalone relocatable export with its own base, never symlinks."""
    source, destination = Path(source).resolve(strict=True), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    manifest = read_manifest(source)
    temporary = destination.with_name(destination.name + ".tmp_" + uuid.uuid4().hex)
    try:
        shutil.copytree(source, temporary)
        shutil.copytree((source / manifest["base"]).resolve(strict=True), temporary / "base")
        manifest = deepcopy(manifest)
        manifest["base"] = "base"
        write_json(temporary / MANIFEST, manifest)
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination
