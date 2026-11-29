"""Residual inference artifacts; optimizer and replay state belong to trainers."""


def export(adapter, destination, metadata, assets):
    from ..checkpoints.bundle import export_composite

    return export_composite(adapter, destination, metadata, assets, expected_kind="residual")


def load(path, device):
    from ..checkpoints.bundle import load_composite

    return load_composite(path, device, expected_kind="residual")
