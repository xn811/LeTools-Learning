"""Thin command-line routing; ROS imports happen only for rollout/evaluation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import signal
import sys

from .common.parallel import PARALLEL_ENV_COUNTS


def main(mode="train"):
    parser = argparse.ArgumentParser(description="LeTools Diffusion PPO and residual SAC")
    parser.add_argument("--config", required=True, help="Post-training YAML")
    parser.add_argument("--source-repo", help="LeTools checkout; otherwise locate it in ancestors")
    parser.add_argument("--policy", choices=("diffusion",))
    parser.add_argument("--rl-algorithm", choices=("ppo", "sac"))
    parser.add_argument("--residual-rl", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable/disable a separate trainable residual over the frozen native policy")
    parser.add_argument("--inference-env", choices=("real", "sim"),
                        help="Task mode; YAML/CLI must explicitly select sim, otherwise defaults to real")
    parser.add_argument("--task-name", help="Registered task, for example icra_task1")
    parser.add_argument("--task-config", help="Optional cloned task YAML; relative paths use --source-repo")
    parser.add_argument("--deploy-config", help="Validated native deploy YAML; relative paths use --source-repo")
    parser.add_argument("--num-envs", type=int, choices=(1, *PARALLEL_ENV_COUNTS))
    parser.add_argument("--parallel-runtime", help="Simulation-only isolated runtime manifest; relative to --source-repo")
    parser.add_argument("--base-ckpt", help="Full native pretrained_model directory")
    parser.add_argument("--device")
    parser.add_argument("--output-root")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--episodes", type=int, help="Standalone evaluation episode count")
    parser.add_argument("--record-rollout-video", action="store_true", default=None,
                        help="Record RGB at each control step during online rollout or standalone evaluation")
    parser.add_argument("--resume", help="Trusted local checkpoint directory or training_state/state.pt")
    parser.add_argument("--continue-from", help="Start a new scheduled phase from a completed phase's full training state")
    parser.add_argument("--checkpoint-manifest", help="Simulation-only frozen checkpoint suite using the original native evaluator")
    parser.add_argument("--checkpoint-update", type=int,
                        help="Evaluate one committed update from the manifest, including an unfinished schedule")
    parser.add_argument("--auto-recover", action="store_true", help="Rebuild owned simulators and resume full saved state after explicit collection sim_faults")
    parser.add_argument("--simulator-create-command", help="Trusted JSON argv used to create this parallel runtime")
    parser.add_argument("--max-recoveries", type=int)
    parser.add_argument("--max-stalled-recoveries", type=int)
    parser.add_argument("--recovery-min-free-gib", type=float)
    parser.add_argument("--evaluate-after-training", action="store_true", help="Run the frozen native suite after automatically recovered training completes")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check-only", action="store_true", help="Model/probability preflight; no ROS, no optimization")
    actions.add_argument("--export-only", action="store_true", help="Export/validate native weights; no ROS or optimization")
    args = parser.parse_args()
    if args.checkpoint_update is not None and not args.checkpoint_manifest:
        parser.error("--checkpoint-update requires --checkpoint-manifest")
    if args.auto_recover and (mode != "train" or args.continue_from
                             or args.check_only or args.export_only or args.checkpoint_manifest
                             or not args.simulator_create_command):
        parser.error("--auto-recover requires normal fresh/resume training and --simulator-create-command")
    if not args.auto_recover and (args.evaluate_after_training or any(value is not None for value in (
            args.simulator_create_command, args.max_recoveries, args.max_stalled_recoveries,
            args.recovery_min_free_gib))):
        parser.error("Automatic recovery/evaluation options require --auto-recover")
    if args.continue_from and (mode != "train" or args.resume or args.check_only or args.export_only or args.checkpoint_manifest):
        parser.error("--continue-from belongs to normal training and starts a new phase; use --resume for sim_faults within a phase")
    if args.checkpoint_manifest and (mode != "evaluate" or args.resume or args.check_only or args.export_only or args.base_ckpt or args.episodes or args.deploy_config):
        parser.error("--checkpoint-manifest belongs to the evaluation entry and uses its frozen checkpoint list/protocol")
    if args.checkpoint_manifest and (args.record_rollout_video or args.parallel_runtime or args.num_envs is not None):
        parser.error("The native checkpoint suite uses its frozen single-environment deployment/video protocol")
    if args.checkpoint_manifest and args.inference_env != "sim":
        parser.error("--checkpoint-manifest is simulation-only; explicitly pass --inference-env sim")
    if mode == "evaluate" and (args.resume or args.export_only):
        parser.error("Evaluate a native exported --base-ckpt; --resume and --export-only are training-entry options")
    if mode == "train" and args.episodes is not None:
        parser.error("--episodes belongs to eval_post_training.py")
    from .bootstrap import configure_source_repo
    from .config import load_config

    source = configure_source_repo(args.source_repo)
    if args.checkpoint_manifest:
        from .sim_evaluation_suite import run_checkpoint_suite
        result = run_checkpoint_suite(args.checkpoint_manifest, source, update_index=args.checkpoint_update)
        print(f"Checkpoint evaluation result: {result}")
        return
    overrides = {
        "policy": {"type": args.policy, "pretrained_path": args.base_ckpt},
        "rl": {"algorithm": args.rl_algorithm, "residual_rl": args.residual_rl},
        "environment": {"inference_env": args.inference_env, "task_name": args.task_name,
                        "task_config": args.task_config, "deploy_config": args.deploy_config, "num_envs": args.num_envs},
        "parallel": {"runtime_manifest": args.parallel_runtime},
        "runtime": {"device": args.device, "seed": args.seed},
        "training": {"output_root": args.output_root, "record_rollout_video": args.record_rollout_video},
        "evaluation": {"episodes": args.episodes, "seed": args.seed},
    }
    cfg = load_config(args.config, source, overrides)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from .workspace import PostTrainingWorkspace

    recovery = None
    previous_term = None
    if args.auto_recover:
        from .sim_recovery import RecoveryController
        if (cfg["checkpointing"]["mode"] != "scheduled" or cfg["environment"]["inference_env"] != "sim"
                or cfg["environment"]["num_envs"] not in PARALLEL_ENV_COUNTS):
            parser.error("Automatic recovery requires scheduled two/four-environment simulation")
        creation = Path(args.simulator_create_command).expanduser()
        recovery = RecoveryController(
            Path(cfg["parallel"]["runtime_manifest"]).parent,
            creation if creation.is_absolute() else source / creation,
            cfg["environment"]["num_envs"],
            inference_env=cfg["environment"]["inference_env"],
            reuse_ready=args.resume is None,
            max_recoveries=args.max_recoveries if args.max_recoveries is not None else 20,
            max_stalled_recoveries=args.max_stalled_recoveries if args.max_stalled_recoveries is not None else 3,
            min_free_gib=args.recovery_min_free_gib if args.recovery_min_free_gib is not None else 10.0,
        )

        def interrupt(_signum, _frame):
            raise KeyboardInterrupt()

        previous_term = signal.signal(signal.SIGTERM, interrupt)
    try:
        workspace = PostTrainingWorkspace(cfg)
        if args.check_only:
            print(json.dumps(workspace.preflight(), indent=2, ensure_ascii=False))
            return
        if args.export_only:
            result = workspace.export_only(args.resume)
        elif mode == "evaluate":
            result = workspace.run_evaluation()
        elif recovery is None:
            result = workspace.train(args.resume, args.continue_from)
        else:
            result = workspace.train(args.resume, recovery=recovery)
        print(f"Post-training result: {result}", flush=True)
        if args.evaluate_after_training:
            import gc
            import torch
            from .sim_recovery import evaluate_after_training
            experiment = workspace.checkpoint_schedule.root
            del workspace
            gc.collect()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            if not recovery.managed:
                recovery.prepare()
            result = evaluate_after_training(
                cfg["parallel"]["runtime_manifest"], source,
                Path(args.config) if Path(args.config).is_absolute() else source / args.config, experiment,
                inference_env=cfg["environment"]["inference_env"],
            )
            print(f"Checkpoint evaluation result: {result}", flush=True)
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            if recovery is not None:
                recovery.close()
        except Exception:
            logging.getLogger("post_training").exception("Automatic recovery could not stop its simulator group")
            if not failed:
                raise
        finally:
            if previous_term is not None:
                signal.signal(signal.SIGTERM, previous_term)
