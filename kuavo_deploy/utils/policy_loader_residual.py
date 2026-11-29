"""Load a residual policy bundle through its own deployment entry."""

from pathlib import Path


def resolve_residual_model_dir(pretrained_path: str | Path) -> Path:
    """Accept a bundle directory, checkpoint directory, or experiment root."""
    root = Path(pretrained_path).expanduser().resolve()
    for candidate in (
        root,
        root / "pretrained_model",
        root / "checkpoints/last/pretrained_model",
    ):
        if (candidate / "policy_bundle.json").is_file():
            return candidate.resolve()
    checkpoints = root / "checkpoints"
    if checkpoints.is_dir():
        for checkpoint in sorted(
            (
                entry
                for entry in checkpoints.iterdir()
                if entry.is_dir() and entry.name.isdigit()
            ),
            key=lambda entry: int(entry.name),
            reverse=True,
        ):
            candidate = checkpoint / "pretrained_model"
            if (candidate / "policy_bundle.json").is_file():
                return candidate.resolve()
    raise FileNotFoundError(
        f"Could not resolve a residual checkpoint containing policy_bundle.json: {root}"
    )


def load_residual_policy_bundle(pretrained_path, device):
    """Return the composed policy and its preprocessing/postprocessing callables."""
    from kuavo_model.post_training.checkpoints.bundle import load_deployment_bundle

    directory = resolve_residual_model_dir(pretrained_path)
    return load_deployment_bundle(directory, device)
