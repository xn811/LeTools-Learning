from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from .config import ROOT, Settings


def _read_info(dataset: Path) -> dict:
    return json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))


def require_compatible(expert: Path, successes: Path) -> None:
    expert_info, success_info = _read_info(expert), _read_info(successes)
    if expert_info["fps"] != success_info["fps"]:
        raise ValueError("Expert and success dataset FPS differ")
    if expert_info["robot_type"] != success_info["robot_type"]:
        raise ValueError("Expert and success dataset robot types differ")
    expert_features, success_features = (
        expert_info["features"],
        success_info["features"],
    )
    if expert_features.keys() != success_features.keys():
        raise ValueError("Expert and success dataset observation/action keys differ")
    for key in expert_features:
        for field in ("dtype", "shape", "names"):
            if expert_features[key].get(field) != success_features[key].get(field):
                raise ValueError(
                    f"Dataset feature {key}.{field} differs between expert and successes"
                )
    if success_info["total_episodes"] < 1:
        raise ValueError("Conversion produced no successful episodes")


def _convert(config: dict, temporary: Path, name: str, log_root: Path) -> None:
    config["hydra"]["run"]["dir"] = str(log_root / name)
    (temporary / f"{name}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    environment = os.environ.copy()
    lerobot_src = str(ROOT / "third_party/lerobot/src")
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (lerobot_src, environment.get("PYTHONPATH")))
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "kuavo_data.CvtRosbag2Lerobot",
            "--config-path",
            str(temporary),
            "--config-name",
            name,
        ],
        cwd=ROOT,
        env=environment,
        check=True,
    )


def refit_act(
    settings: Settings,
    checkpoint: Path,
    bag_dir: Path,
    expert_dataset: Path,
    output: Path,
    profile: dict,
) -> Path:
    success_bags = [path for path in bag_dir.glob("*.bag") if path.is_file()]
    if not success_bags:
        raise ValueError(f"No success bags in {bag_dir}")
    _read_info(expert_dataset)
    output.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load((ROOT / "configs/data/KuavoRosbag2Lerobot.yaml").read_text())
    cfg["dataset"].update(profile)
    converted, mixed = output / "converted", output / "mixed"

    with tempfile.TemporaryDirectory(prefix="kuavo-refit-") as directory:
        temp = Path(directory)
        cfg["rosbag"].update(
            mode="normal", rosbag_dir=str(bag_dir.resolve()), target_dir=str(converted)
        )
        _convert(cfg, temp, "convert_successes", output / "hydra")
        if _read_info(converted / "lerobot")["total_episodes"] != len(success_bags):
            raise ValueError(
                "Some selected bags did not convert. See the conversion log."
            )
        require_compatible(expert_dataset, converted / "lerobot")
        cfg["rosbag"].update(
            mode="merge",
            target_dir=str(mixed),
            lerobot_dir_merge=[
                str(expert_dataset.resolve()),
                str(converted / "lerobot"),
            ],
        )
        _convert(cfg, temp, "merge_expert", output / "hydra")

        config_root = temp / "train"
        (config_root / "total").mkdir(parents=True)
        templates = ROOT / "configs/train/lerobot"
        shutil.copyfile(
            templates / "total/act_total.yaml", config_root / "total/act_total.yaml"
        )
        prior = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        architecture = {
            key: prior[key]
            for key in (
                "chunk_size",
                "n_action_steps",
                "temporal_ensemble_coeff",
                "n_obs_steps",
                "normalization_mapping",
                "vision_backbone",
                "replace_final_stride_with_dilation",
                "pre_norm",
                "dim_model",
                "n_heads",
                "dim_feedforward",
                "feedforward_activation",
                "n_encoder_layers",
                "n_decoder_layers",
                "use_vae",
                "latent_dim",
                "n_vae_encoder_layers",
                "dropout",
                "kl_weight",
                "input_features",
            )
            if key in prior
        }
        train_config = ROOT / "configs/train/lerobot/act.yaml"
        defaults = yaml.safe_load(train_config.read_text(encoding="utf-8"))
        overrides = {
            "dataset": {
                "root": str(mixed / "lerobot"),
                "repo_id": "lerobot/kuavo_post_train",
            },
            "training": {
                **defaults["training"],
                "resume": False,
                "output_dir": str(output / "act"),
                "steps": settings.data_augmentation["act_steps"],
                "save_freq": min(
                    defaults["training"]["save_freq"],
                    settings.data_augmentation["act_steps"],
                ),
            },
            "wandb": {"enable": False},
            "policy": {
                **architecture,
                "type": "act",
                "pretrained_path": str(checkpoint),
                "pretrained_backbone_weights": None,
                "device": settings.base["device"],
            },
        }
        (config_root / "act.yaml").write_text(
            yaml.safe_dump(overrides), encoding="utf-8"
        )
        (output / "act_refit_config.yaml").write_text(
            yaml.safe_dump(overrides), encoding="utf-8"
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "kuavo_model.train",
                "--policy",
                "act",
                "--config-root",
                str(config_root),
                "--no-timestamp",
            ],
            cwd=ROOT,
            check=True,
        )
    result = output / "act/checkpoints/last/pretrained_model"
    if not (result / "model.safetensors").is_file():
        raise FileNotFoundError(
            f"Refit did not produce the native ACT model at {result}"
        )
    return result
