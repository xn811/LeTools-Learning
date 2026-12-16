from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import DEFAULT_CONFIG, ROOT, load_settings


def _add_lerobot_path() -> None:
    lerobot = ROOT / "third_party/lerobot/src"
    if not (lerobot / "lerobot/policies/act/modeling_act.py").is_file():
        raise FileNotFoundError(
            "Pinned LeRobot is missing. Run bash setup_post_train.sh"
        )
    sys.path.insert(0, str(lerobot))


def main() -> None:
    parser = argparse.ArgumentParser(description="ACT post-training for Kuavo")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "train", "collect", "refit"):
        command = commands.add_parser(name)
        command.add_argument("--checkpoint", type=Path, help="Override base.checkpoint")
    train_parser = commands.choices["train"]
    train_parser.add_argument(
        "--rollouts", type=Path, help="Learn from a recorded on-policy batch"
    )
    train_parser.add_argument(
        "--resume",
        action="store_true",
        help="Restore PPO training state from the checkpoint",
    )
    collect_parser = commands.choices["collect"]
    collect_parser.add_argument("--mode", choices=("ppo", "act"), required=True)
    collect_parser.add_argument(
        "--episodes",
        type=int,
        help="Episode count (required for ACT; PPO defaults to its control-step budget)",
    )
    refit_parser = commands.choices["refit"]
    refit_parser.add_argument(
        "--bags", type=Path, required=True, help="Directory of selected success bags"
    )
    refit_parser.add_argument("--expert-dataset", type=Path)
    args = parser.parse_args()
    settings = load_settings(args.config)
    source = (
        (args.checkpoint or Path(settings.base["checkpoint"])).expanduser().resolve()
    )
    expert = None
    if args.command == "refit":
        expert = args.expert_dataset or settings.data_augmentation.get("expert_dataset")
        if expert is None:
            parser.error(
                "refit requires --expert-dataset or data_augmentation.expert_dataset"
            )
    if args.command == "collect":
        if args.episodes is not None and args.episodes < 1:
            parser.error("--episodes must be positive")
        if args.mode == "act" and args.episodes is None:
            parser.error("collect --mode act requires --episodes")
    _add_lerobot_path()
    from . import runner

    if args.command == "check":
        from .rollout import deploy_config, recording_profile, validate_act_environment

        actor, _ = runner.load_actor(settings, source)
        config = deploy_config(settings)
        validate_act_environment(config, actor)
        recording_profile(config, actor, settings.data_augmentation["sample_drop"])
        print(
            f"ACT checkpoint OK: {actor.bundle}; backend={settings.backend}; exec_steps={actor.exec_steps}"
        )
    elif args.command == "train":
        print(runner.train(settings, source, args.rollouts, args.resume))
    elif args.command == "collect":
        actor, state = runner.load_actor(settings, source)
        directory = runner.new_run(
            settings.output_root, f"{settings.backend}_{args.mode}"
        )
        runner.collect(
            settings,
            actor,
            directory,
            mode=args.mode,
            episodes=args.episodes,
            start_episode=len(state["consumed_episodes"]) if state is not None else 0,
        )
        print(directory)
    else:
        print(
            runner.refit(
                settings,
                source,
                args.bags.resolve(),
                Path(expert).expanduser().resolve(),
            )
        )


if __name__ == "__main__":
    main()
