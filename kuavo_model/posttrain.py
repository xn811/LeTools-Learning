"""Single YAML entry point for real ACT collection, SAC training and Critic review."""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

DEFAULTS = {
    "rollout": "deploy/total/deploy_act_posttrain_total.yaml",
    "train": "train/posttrain/total/act_sac_total.yaml",
    "evaluate": None,
}


def merge(base, override):
    result = dict(base)
    for k, v in override.items():
        result[k] = merge(result[k], v) if isinstance(result.get(k), dict) and isinstance(v, dict) else v
    return result


def load_config(path):
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or raw.get("task") not in DEFAULTS:
        raise ValueError("Choose task: rollout, train or evaluate")
    default = DEFAULTS[raw["task"]]
    return merge(yaml.safe_load((ROOT / "configs" / default).read_text()), raw) if default else raw


def validate_evaluation(cfg):
    options = cfg["evaluation"]
    switches = ["save_video", "save_trace"]
    if cfg["task"] == "train":
        switches.append("enabled")
        for key in ("num_success", "num_failure"):
            if type(options[key]) is not int or options[key] < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
    if any(type(options[k]) is not bool for k in switches):
        raise ValueError("Evaluation switches must be booleans")
    if options.get("enabled", True) and not (options["save_trace"] or options["save_video"]):
        raise ValueError("Select save_trace or save_video")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate files without ROS, model execution or output writes"
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg["task"] != "rollout":
        validate_evaluation(cfg)
    if not args.dry_run:
        sys.path.insert(1, str(ROOT / "third_party/lerobot/src"))
    if cfg["task"] == "rollout":
        from kuavo_deploy.eval_posttrain import run
    elif cfg["task"] == "train":
        from kuavo_model.act_sac.trainer import run
    else:
        from kuavo_model.act_sac.evaluation import run
    run(cfg, args.dry_run)
    if args.dry_run:
        print("PASS_DRY_RUN", cfg["task"])


if __name__ == "__main__":
    main()
