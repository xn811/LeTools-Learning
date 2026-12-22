"""Dispatch using the checkpoint's preprocessing contract."""

import json
from pathlib import Path


def mask_spec(path):
    steps = json.loads((Path(path) / "policy_preprocessor.json").read_text())["steps"]
    names = [s.get("registry_name") or s.get("class", "").split(".")[-1] for s in steps]
    key = "kuavo_masked_raw_state_v1"
    if key not in names:
        return None
    if any(n in ("normalizer_processor", "NormalizerProcessorStep") for n in names[: names.index(key)]):
        raise ValueError("Mask must precede normalization")
    if names.count(key) != 1 or not any(
        name in ("normalizer_processor", "NormalizerProcessorStep") for name in names[names.index(key) + 1 :]
    ):
        raise ValueError("Expected one raw-state mask before normalization")
    from kuavo_masked.common.mask_contract import ObservationMask

    if ObservationMask.from_dict(steps[names.index(key)]["config"]["contract"]) != ObservationMask():
        raise ValueError("Expected a raw-state mask at index 15")
    return {"observation.state": {"index": 15, "value": 0.0, "before_normalization": True}}


def load_native_policy_bundle(path, device, *, strict=True):
    """Use a private config for offline backbone initialization and device placement."""
    from tempfile import TemporaryDirectory

    import torch

    path = Path(path).resolve(strict=True)
    device = torch.device(device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    masked = mask_spec(path)
    if masked:
        from kuavo_deploy.utils import policy_loader_masked as loader
    else:
        from kuavo_deploy.utils import policy_loader as loader
    with TemporaryDirectory() as work:
        bundle = Path(work)
        config = json.loads((path / "config.json").read_text())
        config["pretrained_backbone_weights"] = None
        (bundle / "config.json").write_text(json.dumps(config))
        for f in (path / "model.safetensors", *path.glob("policy_*")):
            if f.name == "policy_preprocessor.json":
                spec = json.loads(f.read_text())
                for step in spec["steps"]:
                    if step.get("registry_name") == "device_processor":
                        step["config"]["device"] = str(device)
                (bundle / f.name).write_text(json.dumps(spec))
            else:
                (bundle / f.name).symlink_to(f)
        kwargs = {"policy_type": "act"} if masked else {}
        policy, pre, post, _ = loader.load_native_policy_bundle(bundle, device, strict=strict, **kwargs)
    return policy, pre, post, path
