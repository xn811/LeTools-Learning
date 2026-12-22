"""Resolve real ACT settings before loading ROS or opening a control session."""

import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from kuavo_data.posttrain.dataset import bundle_fingerprints, check_model
from kuavo_deploy.config import ConfigEnv, ConfigInference, KuavoConfig
from kuavo_deploy.safety.safety_supervisor_posttrain import SafetySupervisor
from kuavo_deploy.utils.exploration import exploration_for
from kuavo_deploy.utils.policy_loader_posttrain import mask_spec


@dataclass
class RealEnv(ConfigEnv):
    qiangnao_base_grip: bool = True


@dataclass
class RealInference(ConfigInference):
    safety_enabled: bool = True
    safety_config: str = ""
    safety: dict = field(default_factory=dict)


def buffer_directory(post):
    name = post["output_name"]
    if not re.fullmatch(r"[\w.-]+", name) or name in (".", ".."):
        raise ValueError("output_name must be a single directory name")
    suffix = (
        "zero_noise"
        if post["zero_noise"]
        else "ar1_rho{ar1_rho}_armstd{arm_std_rad}rad_gripstd{gripper_std}_armmax{arm_max_abs_rad}rad_gripmax{gripper_max_abs}".format(
            **post["exploration"]
        )
    )
    return Path(post["dataset_root"]) / "buffer" / f"{name}_{suffix}"


def prepare(cfg):
    post = cfg["post_train"]
    if any(type(post[k]) is not bool for k in ("record", "zero_noise")):
        raise ValueError("record and zero_noise must be YAML booleans")
    if post["record"] and (not post["dataset_root"] or str(post["dataset_root"]).startswith("/path/to/")):
        raise ValueError("Set post_train.dataset_root before recording")
    exploration_for(post, 0)
    buffer_directory(post)

    env = RealEnv(**deepcopy(cfg["env"]))
    inf = RealInference(**cfg["inference"])
    env.real = True
    env.env_name = "Kuavo-Real"
    env.validate()
    if not (
        env.inference_env == "real"
        and env.which_arm == "both"
        and env.only_arm is True
        and env.control_mode == "joint"
        and env.eef_type == "qiangnao"
        and env.qiangnao_base_grip is True
        and not env.direct_to_wbc
        and not env.is_binary
        and not env.use_delta
        and env.ratio == 1
        and env.ros_rate == 10
        and inf.policy_type == "act"
        and inf.safety_enabled is True
        and not inf.async_inference
        and not inf.rtc_lite_enabled
        and not inf.rtc_full_enabled
        and inf.eval_episodes == 1
        and type(inf.max_episode_steps) is int
        and inf.max_episode_steps > 0
    ):
        raise ValueError(
            "Requires supervised 10 Hz real synchronous bimanual ACT with continuous Qiangnao Base grip"
        )
    if not re.fullmatch(r"cpu|cuda(:\d+)?", inf.device):
        raise ValueError("Invalid inference device")
    if not inf.safety:
        inf.safety = yaml.safe_load(Path(inf.safety_config).read_text())
    SafetySupervisor(**inf.safety)
    for key, n in (("joint_q", 14), ("gripper", 2)):
        lo, hi = (np.asarray(env.limits[key][side], dtype=float) for side in ("min", "max"))
        if (
            lo.shape != (n,)
            or hi.shape != (n,)
            or not np.isfinite([lo, hi]).all()
            or not (lo < hi).all()
            or (key == "gripper" and (lo.min() < 0 or hi.max() > 1))
        ):
            raise ValueError(f"Invalid {key} bounds")
    if not Path(inf.go_bag_path).is_file():
        raise FileNotFoundError(inf.go_bag_path)
    base = Path(inf.pretrained_path)
    model = check_model(base)
    bundle_fingerprints(base)
    mask_spec(base)
    phase = cfg.get("grasp_phase")
    if phase is not None and (
        not isinstance(phase, dict)
        or set(phase) != {"topic", "close_threshold"}
        or not isinstance(phase["topic"], str)
        or not phase["topic"].strip()
        or not 0 < phase["close_threshold"] < 1
    ):
        raise ValueError("Specify a phase topic and close_threshold in (0,1)")
    if (
        env.head_init is not None
        or env.arm_state_keys != ["joint_q", "gripper"]
        or set(env.obs_key_map) != {"head_cam_h", "wrist_cam_l", "wrist_cam_r", "joint_q", "qiangnao"}
    ):
        raise ValueError("Use the real three-camera bimanual observation layout and external head control")
    for key, info in env.obs_key_map.items():
        expected = {"joint_q": "sensorsData", "qiangnao": "JointState"}.get(key, "CompressedImage")
        if not info[0] or info[1] != expected or type(info[2]) is not int or info[2] <= 0:
            raise ValueError(f"Bad topic, type or frequency for {key}")
        if key.endswith(("_h", "_l", "_r")):
            if info[3] == "${env.image_size}":
                info[3] = env.image_size
            if model["input_features"]["observation.images." + key]["shape"] != [3, *reversed(info[3])]:
                raise ValueError(f"Camera shape mismatch: {key}")
    env.obs_key_map = env.build_obs_key_map()
    return KuavoConfig(env=env, inference=inf)
