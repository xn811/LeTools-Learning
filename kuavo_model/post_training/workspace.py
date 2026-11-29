"""Linux Diffusion PPO and residual SAC training, recovery and deployment export."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import logging
import json
from pathlib import Path
import sys
import traceback
import uuid

import torch
import yaml

from .algorithms.ppo.rollout_buffer import RolloutBuffer
from .algorithms.factory import create_training_components
from .checkpoints.exporter import save_training_state, update_last_pointer
from .checkpoints.bundle import export_and_validate
from .checkpoints.loader import checkpoint_update_index, fingerprint
from .checkpoints.schedule import CheckpointSchedule
from .common.metrics import MetricLogger, write_json
from .common.optimization import restore_rng, rng_state, seed_everything
from .common.transitions import Transition
from .environments.sim_faults import SimulationFault
from .registry import create_policy_and_objective
from .tasks.registry import require_simulation, resolve_task


def synthetic_history(adapter):
    return {key: torch.zeros(
        (1, adapter.spec.n_obs_steps, *shape),
        dtype=torch.uint8 if key in adapter.spec.image_keys else torch.float32
    ) for key, shape in adapter.feature_shapes.items()}


class PostTrainingWorkspace:
    def __init__(self, cfg):
        self.cfg = cfg
        env = cfg["environment"]
        self.task = resolve_task(env["inference_env"], env["task_name"], env["task_config"])
        requested = torch.device(cfg["runtime"]["device"])
        if requested.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Configured CUDA device is unavailable")
        seed_everything(cfg["runtime"]["seed"])
        self.adapter, objective = create_policy_and_objective(cfg)
        self.deployment = self.task.load_and_validate_deployment(cfg, self.adapter.spec)
        self.critic, self.trainer = create_training_components(cfg, self.adapter, objective)
        self.base_fingerprint = fingerprint(self.adapter.checkpoint)
        self.update_index = 0
        self.total_env_steps = 0
        self.total_decisions = 0
        self.total_episodes = 0
        self.best_score = None
        self.run_dir = None
        self.logger = None
        self.last_observation = synthetic_history(self.adapter)
        self.last_saved_update = None
        self.checkpoint_schedule = None
        self.restored_schedule = None
        self.continuation_parent = None

    def semantic_contract(self):
        policy = {k: v for k, v in self.cfg["policy"].items() if k != "pretrained_path"}
        if policy["type"] == "diffusion":
            policy = {k: v for k, v in policy.items() if not k.startswith("act_log_std_")}
        environment = {k: v for k, v in self.cfg["environment"].items() if k not in {"deploy_config", "task_config"}}
        rl = dict(self.cfg["rl"])
        if not rl["residual_rl"]:
            rl.pop("residual_rl")  # Preserve the old direct-PPO recovery contract.
        contract = {
            "policy": policy, "rl": rl,
            "critic": self.cfg["critic"], "reward": self.cfg["reward"],
            "environment": environment, "deployment": asdict(self.deployment.env),
            "task_definition": self.task.definition,
            "action_spec": asdict(self.adapter.spec),
        }
        contract[self.cfg["rl"]["algorithm"]] = self.cfg[self.cfg["rl"]["algorithm"]]
        if self.cfg["rl"]["residual_rl"]:
            contract["residual"] = self.cfg["residual"]
        if self.cfg["rl"]["algorithm"] == "sac":
            contract["entropy_kind"] = self.adapter.entropy_kind
        return contract

    @torch.no_grad()
    def preflight(self):
        snapshot = rng_state()
        try:
            if self.cfg["training"].get("record_rollout_video", False):
                from .common.rollout_video import ffmpeg_executable
                ffmpeg_executable()
            observation = synthetic_history(self.adapter)
            if self.cfg["rl"]["algorithm"] == "sac":
                return {"policy_type": self.adapter.spec.policy_type, "algorithm": "sac",
                        "residual_rl": self.cfg["rl"]["residual_rl"],
                        "inference_env": self.task.inference_env, "task_name": self.task.task_name,
                        "action_spec": asdict(self.adapter.spec), "capabilities": asdict(self.adapter.capabilities),
                        "actor_trainable_parameters": sum(p.numel() for p in self.trainer.actor_parameters),
                        "critic_trainable_parameters": sum(p.numel() for p in self.trainer.critic_parameters),
                        "ros_connected": False, "num_envs": self.cfg["environment"]["num_envs"],
                        "checkpointing": self.cfg["checkpointing"],
                        **self.trainer.preflight(observation)}
            sample = self.adapter.sample_for_rollout(observation)
            if not torch.isfinite(sample.env_actions).all() or not torch.isfinite(sample.old_log_prob).all():
                raise FloatingPointError("Policy probe produced a nonfinite action/log probability")
            value = self.critic(observation)
            if value.shape != (1,) or not torch.isfinite(value).all():
                raise FloatingPointError("Value encoder/head probe failed")
            worst = 0.0
            for index in self.trainer.objective.term_indices(sample):
                recomputed = self.adapter.evaluate_log_prob(observation, sample, index).log_prob
                if not torch.isfinite(recomputed).all():
                    raise FloatingPointError("Preflight probability recomputation is nonfinite")
                worst = max(worst, float((recomputed - sample.old_log_prob[:, index]).abs().max()))
            if worst > self.cfg["ppo"]["initial_ratio_tolerance"]:
                raise RuntimeError(f"Preflight behavior log-prob mismatch: {worst:g}")
            return {
                "policy_type": self.adapter.spec.policy_type,
                "inference_env": self.task.inference_env, "task_name": self.task.task_name,
                "task_config": str(self.task.config_path),
                "action_spec": asdict(self.adapter.spec),
                "capabilities": asdict(self.adapter.capabilities),
                "initial_log_ratio_error": worst,
                "actor_trainable_parameters": sum(p.numel() for p in self.trainer.actor_parameters),
                "critic_trainable_parameters": sum(p.numel() for p in self.trainer.critic_parameters),
                "ros_connected": False, "optimizer_steps": 0,
                "simulator_seed_controlled": False if self.task.inference_env == "sim" else None,
                "record_rollout_video": self.cfg["training"].get("record_rollout_video", False),
                "num_envs": self.cfg["environment"]["num_envs"],
                "checkpointing": self.cfg["checkpointing"],
                "target_updates": (self.cfg["checkpointing"]["evaluation_every_updates"]
                                   * self.cfg["checkpointing"]["evaluation_checkpoint_count"]
                                   if self.cfg["checkpointing"]["mode"] == "scheduled" else None),
            }
        finally:
            restore_rng(snapshot)
            self.adapter.reset_episode()

    def create_run(self, mode):
        if self.run_dir is not None:
            raise RuntimeError("Workspace already owns an output run")
        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        name = (f"{self.cfg['training']['run_name']}_{self.adapter.spec.policy_type}_"
                f"{mode}_{stamp}_{uuid.uuid4().hex[:6]}")
        self.run_dir = Path(self.cfg["training"]["output_root"]) / name
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.logger = MetricLogger(self.run_dir)
        (self.run_dir / "config_resolved.yaml").write_text(
            yaml.safe_dump(self.cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        write_json(self.run_dir / "base_checkpoint_fingerprint.json", self.base_fingerprint)
        write_json(self.run_dir / "semantic_contract.json", self.semantic_contract())
        write_json(self.run_dir / "task_definition.json", {
            "source": str(self.task.config_path), "definition": self.task.definition,
        })
        print(f"Post-training run: {self.run_dir}", flush=True)
        return self.run_dir

    def resume(self, path, *, new_phase=False):
        supplied = Path(path).expanduser()
        candidate = supplied if supplied.name.endswith(".pt") else supplied / "training_state/state.pt"
        marker = candidate.parent.parent.parent / ".schedule.json"
        if marker.is_file():
            if self.cfg["checkpointing"]["mode"] != "scheduled":
                raise ValueError("Resume a scheduled checkpoint with checkpointing.mode: scheduled")
            information = json.loads(marker.read_text())
            settings = information["settings"] if new_phase else self.cfg["checkpointing"]
            schedule = CheckpointSchedule.open(information["experiment_root"], settings)
            evaluation = {"at_checkpoints": False, **schedule.marker["evaluation"]}
            if schedule.directory != marker.parent.resolve() or evaluation != self.cfg["evaluation"]:
                raise ValueError("Scheduled checkpoint location/evaluation protocol changed")
            latest = schedule.latest()
            if supplied.name != "last" and candidate.parent.parent.resolve() != latest:
                raise ValueError(f"Scheduled resume requires the latest committed state: {latest}; use a new base experiment for a branch")
            path = latest / "training_state/state.pt"
            self.restored_schedule = None if new_phase else schedule
        else:
            if new_phase:
                raise ValueError("--continue-from requires a completed scheduled training checkpoint")
            if self.cfg["checkpointing"]["mode"] == "scheduled":
                raise ValueError("Cannot resume a legacy state into a scheduled experiment; start from a native base checkpoint")
            path = supplied.resolve()
        if path.is_dir():
            path = path / "training_state/state.pt"
        # This contains optimizer/RNG Python objects and is a trusted local
        # checkpoint produced by this module, not an arbitrary downloaded file.
        if new_phase:
            schedule.acquire()
        try:
            if new_phase:
                manifest = json.loads(schedule.manifest.read_text())
                records = schedule.records()
                expected_pins = [schedule.start_update + schedule.settings["evaluation_every_updates"] * index
                                 for index in range(1, schedule.settings["evaluation_checkpoint_count"] + 1)]
                if (not manifest.get("complete") or schedule.latest() != latest
                        or int(latest.name) != schedule.target_update
                        or [row["update_index"] for row in records if row["evaluation_checkpoint"]] != expected_pins):
                    raise ValueError("Continue only from the completed parent's latest scheduled checkpoint")
            state = torch.load(path, map_location=self.adapter.device, weights_only=False)
        finally:
            if new_phase:
                schedule.release()
        if state.get("format_version") != 1 or not state.get("resume_allowed", False):
            raise ValueError("Not a supported complete update-boundary training checkpoint")
        if state["base_fingerprint"] != self.base_fingerprint:
            raise ValueError("Resume base checkpoint or native processors changed")
        if state["semantic_contract"] != self.semantic_contract():
            raise ValueError("Resume changed model, algorithm, reward, control or environment semantics")
        if self.restored_schedule and state.get("checkpoint_schedule") != self.restored_schedule.identity():
            raise ValueError("Training state belongs to a different scheduled experiment")
        if new_phase and state.get("checkpoint_schedule") != schedule.identity():
            raise ValueError("Parent training state belongs to a different scheduled experiment")
        if hasattr(self.trainer, "bind_storage"):
            self.trainer.bind_storage(Path(path).resolve().parents[3])
        self.trainer.load_state_dict(state["trainer"])
        for key, value in state["counters"].items():
            setattr(self, key, int(value))
        self.best_score = state.get("best_score")
        restore_rng(state["rng"])
        if new_phase:
            if self.update_index != schedule.target_update:
                raise ValueError("Parent training-state counter differs from its completed schedule")
            if self.update_index % self.cfg["checkpointing"]["recovery_every_updates"]:
                raise ValueError("Parent update is not a recovery boundary for the new phase")
            self.continuation_parent = {
                "training_state": str(Path(path).resolve()), "checkpoint_schedule": schedule.identity(),
                "update_index": self.update_index, "total_env_steps": self.total_env_steps,
            }
        return path

    def save_checkpoint(self, metadata=None):
        if fingerprint(self.adapter.checkpoint) != self.base_fingerprint:
            raise RuntimeError("Source checkpoint/processors changed during online training")
        directory = self.checkpoint_schedule.directory if self.checkpoint_schedule else self.run_dir / "checkpoints"
        experiment_root = self.checkpoint_schedule.root if self.checkpoint_schedule else self.run_dir
        if hasattr(self.trainer, "bind_storage"):
            self.trainer.bind_storage(experiment_root)
        root = directory / f"{self.update_index:06d}"
        if root.exists():
            raise FileExistsError(root)
        # Commit the entire checkpoint only after native validation and training
        # state saving. Numeric-directory fallback must not select failed exports.
        pending = root.parent / (".pending_" + root.name + "_" + uuid.uuid4().hex[:8])
        pending.mkdir(parents=True)
        bundle, result = export_and_validate(
            self.adapter, pending / "pretrained_model",
            {"update_index": self.update_index, "total_env_steps": self.total_env_steps,
             "inference_env": self.task.inference_env, "task_name": self.task.task_name,
             "algorithm": self.cfg["rl"]["algorithm"], "residual_rl": self.cfg["rl"]["residual_rl"],
             "advantage": self.cfg["rl"]["advantage"], "base_fingerprint": self.base_fingerprint,
             "diffusion_logprob_scope": (self.cfg["ppo"]["diffusion_logprob_scope"]
                                         if self.cfg["rl"]["algorithm"] == "ppo" and not self.cfg["rl"]["residual_rl"] else None),
             **(self.checkpoint_schedule.metadata(self.update_index) if self.checkpoint_schedule else {}),
             **(metadata or {})}, self.last_observation, experiment_root / "assets",
        )
        write_json(pending / "validation.json", result)
        save_training_state(pending / "training_state/state.pt", {
            "format_version": 1, "resume_allowed": True,
            "base_fingerprint": self.base_fingerprint, "semantic_contract": self.semantic_contract(),
            "config": self.cfg, "trainer": self.trainer.state_dict(), "rng": rng_state(),
            "counters": {key: getattr(self, key) for key in
                         ("update_index", "total_env_steps", "total_decisions", "total_episodes")},
            "best_score": self.best_score,
            "checkpoint_schedule": self.checkpoint_schedule.identity() if self.checkpoint_schedule else None,
        })
        if hasattr(self.trainer, "save_replay_manifest"):
            self.trainer.save_replay_manifest(pending / "training_state")
        pending.rename(root)
        # The complete numeric directory is already committed even if pointer
        # publication or subsequent pruning is interrupted.
        self.last_saved_update = self.update_index
        if self.checkpoint_schedule:
            self.checkpoint_schedule.publish()
        else:
            update_last_pointer(root.parent, root)
        if hasattr(self.trainer, "prune_storage"):
            self.trainer.prune_storage(experiment_root)
        self.logger.record("checkpoint", path=str(root / "pretrained_model"), **result)
        return root

    def export_only(self, resume=None):
        self.preflight()
        if resume:
            self.resume(resume)
        self.create_run("export")
        return self.save_checkpoint({"zero_online_updates": self.update_index == 0}) / "pretrained_model"

    def _new_environment(self):
        if self.cfg["environment"]["num_envs"] > 1:
            require_simulation(self.cfg["environment"], "Parallel ROS simulation backend")
            from .environments.sim_parallel_pool import ParallelEnvironmentPool
            pool = ParallelEnvironmentPool(self.cfg, self.adapter.spec, self.adapter.feature_shapes, self.run_dir)
            self.logger.record("parallel_workers", identities=pool.identities)
            return pool
        return self.task.create_environment(self.cfg, self.adapter, self.deployment)

    def _begin_episode_video(self, environment, phase, episode):
        if not self.cfg["training"].get("record_rollout_video", False):
            return None
        from .common.rollout_video import EpisodeVideoRecorder
        directory = (self.run_dir / "rollout_videos" / phase / f"policy_{self.update_index:06d}"
                     / f"episode_{episode:06d}")
        recorder = EpisodeVideoRecorder(directory, self.adapter.spec.image_keys, self.adapter.spec.control_hz)
        environment.set_video_recorder(recorder)
        return recorder

    def _finish_episode_video(self, environment, recorder, phase, episode, result, error):
        if recorder is None:
            return
        try:
            environment.set_video_recorder(None)
            if error is None and sys.exc_info()[1] is not None:
                error = repr(sys.exc_info()[1])
            report = recorder.close(
                phase=phase, episode=episode, env_id=0, policy_version=self.update_index,
                policy_version_scope="current_workspace_update_counter",
                algorithm=self.cfg["rl"]["algorithm"], residual_rl=self.cfg["rl"]["residual_rl"],
                policy_kind=getattr(self.adapter, "bundle_kind", self.adapter.spec.policy_type),
                source_checkpoint=str(self.adapter.checkpoint), episode_failed=error is not None,
                source_checkpoint_update_index=checkpoint_update_index(self.adapter.checkpoint),
                episode_error=error, success=bool(result and result.info["success"]),
                stop_reason="invalid_episode" if error else (result.info["stop_reason"] if result else "not_started"),
            )
            self.logger.record("rollout_video", **report)
            if not report["complete"]:
                logging.getLogger("post_training").warning("Incomplete rollout video: %s", report)
        except Exception:
            # Recording errors cannot turn a native failure into a normal
            # terminal, replace its exception, or fabricate an optimizer update.
            logging.getLogger("post_training").exception("Rollout video finalization failed")

    def collect_rollout(self, environment):
        if self.cfg["rl"]["algorithm"] == "sac":
            from .algorithms.sac.sim_parallel_collector import collect
            return collect(self, environment)
        if self.cfg["environment"]["num_envs"] > 1:
            from .algorithms.ppo.sim_parallel_collector import collect_parallel
            return collect_parallel(self, environment)
        rollout = RolloutBuffer(self.update_index)
        collected_steps = 0
        minimum = self.cfg["ppo"]["rollout_min_env_steps"]
        if self.cfg["training"]["total_env_steps"] is not None:
            minimum = min(minimum, self.cfg["training"]["total_env_steps"] - self.total_env_steps)
        while collected_steps < minimum:
            episode_start = len(rollout)
            episode_return = 0.0
            episode_steps = 0
            clipped = 0
            result = None
            failed = False
            recorder = None
            episode_error = None
            try:
                recorder = self._begin_episode_video(environment, "train", self.total_episodes + 1)
                self.adapter.reset_episode()
                observation = environment.reset()
                while True:
                    with torch.no_grad():
                        sample = self.adapter.sample_for_rollout(
                            observation, policy_version=self.update_index
                        )
                        value = float(self.critic(observation)[0])
                    result = environment.step(sample.env_actions)
                    with torch.no_grad():
                        next_value = 0.0 if result.terminated else float(self.critic(result.observation)[0])
                    if result.steps_executed == 0:
                        rollout.merge_late_boundary(
                            result, self.cfg["ppo"]["gamma"], episode_start, next_value
                        )
                    else:
                        rollout.append(Transition(
                            observation, sample, result.reward, value, next_value,
                            result.terminated, result.truncated, result.steps_executed, info=result.info
                        ))
                        self.total_decisions += 1
                        self.total_env_steps += result.steps_executed
                        collected_steps += result.steps_executed
                        episode_steps += result.steps_executed
                    episode_return += sum(result.info["reward_terms"].values())
                    clipped += result.info.get("clipped_action_dimensions", 0)
                    observation = result.observation
                    self.last_observation = observation
                    if result.terminated or result.truncated:
                        break
            except BaseException as error:
                failed = True
                episode_error = repr(error)
                self.logger.record(
                    "invalid_episode", phase="collection", error=repr(error),
                    episode_steps=episode_steps, discarded_rollout_transitions=len(rollout)
                )
                raise
            finally:
                try:
                    self._finish_episode(environment, suppress_errors=failed)
                finally:
                    self._finish_episode_video(environment, recorder, "train", self.total_episodes + 1,
                                               result, episode_error)
            self.total_episodes += 1
            self.logger.record(
                "episode", phase="train", episode=self.total_episodes,
                policy_version=self.update_index, success=bool(result.info["success"]),
                stop_reason=result.info["stop_reason"], episode_return=episode_return,
                physical_steps=episode_steps, clipped_action_dimensions=clipped,
                total_env_steps=self.total_env_steps,
            )
        return rollout

    @torch.no_grad()
    def evaluate(self, environment, episodes, seed):
        if self.cfg["environment"]["num_envs"] > 1:
            from .algorithms.ppo.sim_parallel_collector import evaluate_parallel
            return evaluate_parallel(self, environment, episodes, seed)
        snapshot = rng_state()
        returns, successes, lengths = [], [], []
        try:
            seed_everything(seed)
            for episode in range(episodes):
                episode_return, episode_steps = 0.0, 0
                result = None
                failed = False
                recorder = None
                episode_error = None
                try:
                    recorder = self._begin_episode_video(environment, "evaluation", episode + 1)
                    self.adapter.reset_episode()
                    observation = environment.reset()
                    while True:
                        sample = self.adapter.sample_for_rollout(observation, deterministic=True)
                        result = environment.step(sample.env_actions)
                        episode_steps += result.steps_executed
                        episode_return += sum(result.info["reward_terms"].values())
                        observation = result.observation
                        if result.terminated or result.truncated:
                            break
                except BaseException as error:
                    failed = True
                    episode_error = repr(error)
                    self.logger.record("invalid_episode", phase="evaluation", error=repr(error))
                    raise
                finally:
                    try:
                        self._finish_episode(environment, suppress_errors=failed)
                    finally:
                        self._finish_episode_video(environment, recorder, "evaluation", episode + 1,
                                                   result, episode_error)
                returns.append(episode_return)
                lengths.append(episode_steps)
                successes.append(bool(result.info["success"]))
                self.logger.record(
                    "episode", phase="evaluation", episode=episode + 1,
                    episode_return=episode_return, success=successes[-1], physical_steps=episode_steps,
                    stop_reason=result.info["stop_reason"],
                )
            summary = {"episodes": episodes, "successes": sum(successes),
                       "success_rate": sum(successes) / episodes, "mean_return": sum(returns) / episodes,
                       "mean_physical_steps": sum(lengths) / episodes,
                       "policy_rng_seed": seed,
                       "inference_env": self.task.inference_env, "task_name": self.task.task_name,
                       "simulator_seed_controlled": False if self.task.inference_env == "sim" else None,
                       "policy_mode": getattr(self.adapter, "bundle_kind", self.adapter.spec.policy_type),
                       "algorithm": self.cfg["rl"]["algorithm"], "residual_rl": self.cfg["rl"]["residual_rl"]}
            self.logger.record("evaluation", update_index=self.update_index, **summary)
            return summary
        finally:
            restore_rng(snapshot)
            self.adapter.reset_episode()

    def _finish_episode(self, environment, suppress_errors=False):
        try:
            environment.finish_episode()
        except BaseException as error:
            self.logger.record("cleanup_error", phase="episode_reset", error=repr(error))
            if not suppress_errors:
                raise

    def _close_environment(self, environment, suppress_errors=False):
        if environment is not None:
            try:
                environment.close()
            except BaseException as error:
                self.logger.record("cleanup_error", error=repr(error))
                logging.getLogger("post_training").exception("ROS cleanup failed")
                if not suppress_errors:
                    raise

    def run_evaluation(self):
        probe = self.preflight()
        self.create_run("evaluate")
        self.logger.record("preflight", **probe)
        environment = None
        try:
            environment = self._new_environment()
            result = self.evaluate(
                environment, self.cfg["evaluation"]["episodes"], self.cfg["evaluation"]["seed"]
            )
            write_json(self.run_dir / "evaluation.json", result)
            return self.run_dir
        finally:
            self._close_environment(environment, suppress_errors=sys.exc_info()[0] is not None)

    def train(self, resume=None, continue_from=None, recovery=None):
        if recovery is not None:
            require_simulation(self.cfg["environment"], "Automatic simulator recovery")
        if continue_from and (resume or self.cfg["checkpointing"]["mode"] != "scheduled"):
            raise ValueError("--continue-from is a new scheduled phase and cannot be combined with --resume")
        if self.cfg["checkpointing"]["mode"] == "scheduled":
            return self.train_scheduled(resume, continue_from, recovery)
        if recovery is not None:
            raise ValueError("Automatic simulator recovery requires scheduled checkpoints")
        probe = self.preflight()
        resumed_from = str(self.resume(resume)) if resume else None
        self.create_run(self.cfg["rl"]["algorithm"])
        self.logger.record("preflight", resumed_from=resumed_from, **probe)
        environment = None
        try:
            # Validate native deployment export before connecting to ROS.
            self.save_checkpoint({"initial_checkpoint": True, "resumed_from": resumed_from})
            if self.total_env_steps < self.cfg["training"]["total_env_steps"]:
                environment = self._new_environment()
            while self.total_env_steps < self.cfg["training"]["total_env_steps"]:
                rollout = self.collect_rollout(environment)
                self.update_index += 1
                summary = self.trainer.update(rollout, self.update_index)
                self.logger.record(
                    self.cfg["rl"]["algorithm"] + "_update", update_index=self.update_index, total_env_steps=self.total_env_steps, **summary
                )
                if self.cfg["training"]["save_rollouts"]:
                    save_training_state(
                        self.run_dir / "rollouts" / f"{self.update_index:06d}.pt",
                        {"policy_version": rollout.policy_version, "transitions": rollout.payload()}
                    )
                evaluation = None
                frequency = self.cfg["training"]["eval_every_updates"]
                if frequency and self.update_index % frequency == 0:
                    evaluation = self.evaluate(
                        environment, self.cfg["training"]["eval_episodes"], self.cfg["training"]["eval_seed"]
                    )
                improved = False
                if evaluation:
                    score = (evaluation["success_rate"], evaluation["mean_return"])
                    improved = self.best_score is None or score > tuple(self.best_score)
                    if improved:
                        self.best_score = score
                if (self.update_index % self.cfg["training"]["save_every_updates"] == 0
                        or evaluation or self.total_env_steps >= self.cfg["training"]["total_env_steps"]):
                    root = self.save_checkpoint({"evaluation": evaluation})
                    if improved:
                        best = root.parent / "best"
                        temporary = root.parent / (".best_" + uuid.uuid4().hex[:8])
                        temporary.symlink_to(root.name, target_is_directory=True)
                        temporary.replace(best)
                del rollout
            write_json(self.run_dir / "completed.json", {
                "updates": self.update_index, "total_env_steps": self.total_env_steps,
                "total_episodes": self.total_episodes, "stop_reason": "physical_step_budget_reached_at_episode_boundary",
            })
            return self.run_dir
        except BaseException as error:
            write_json(self.run_dir / "failure.json", {
                "error": repr(error), "traceback": traceback.format_exc(),
                "attempted_update": self.update_index, "total_env_steps": self.total_env_steps,
                "last_complete_checkpoint_update": self.last_saved_update,
                "resume": "use only a completed checkpoint referenced by checkpoints/last",
            })
            self.logger.record("failed", error=repr(error))
            raise
        finally:
            self._close_environment(environment, suppress_errors=sys.exc_info()[0] is not None)

    def _evaluate_scheduled_checkpoint(self):
        """The caller must close every rollout worker before native deployment."""
        from .sim_recovery import evaluate_after_training

        runtime = self.cfg["parallel"]["runtime_manifest"]
        report = evaluate_after_training(
            runtime, self.cfg["source_repo"], self.run_dir / "config_resolved.yaml",
            self.checkpoint_schedule.root, inference_env=self.task.inference_env,
            update_index=self.update_index,
        )
        result = json.loads(report.read_text())
        if (not result.get("complete") or len(result.get("results", [])) != 1
                or result["results"][0].get("update_index") != self.update_index
                or not result["results"][0].get("valid")):
            raise RuntimeError(f"Checkpoint evaluation did not complete: {report}")
        self.logger.record("native_checkpoint_evaluation", update_index=self.update_index,
                           report=str(report), success_rate=result["results"][0]["success_rate"])

    def train_scheduled(self, resume=None, continue_from=None, recovery=None):
        probe = self.preflight()
        supplied = continue_from or resume
        resumed_from = str(self.resume(supplied, new_phase=bool(continue_from))) if supplied else None
        self.create_run(self.cfg["rl"]["algorithm"])
        if self.restored_schedule:
            self.checkpoint_schedule = self.restored_schedule
            (self.run_dir / "checkpoints").symlink_to(self.checkpoint_schedule.directory, target_is_directory=True)
            (self.run_dir / "evaluation_checkpoints.json").symlink_to(self.checkpoint_schedule.manifest)
            self.last_saved_update = self.update_index
            self.logger.record("recovery_restored", update_index=self.update_index,
                               total_env_steps=self.total_env_steps, checkpoint_store=str(self.checkpoint_schedule.root))
        else:
            self.checkpoint_schedule = CheckpointSchedule.create(
                self.run_dir, self.cfg["checkpointing"], self.cfg["evaluation"],
                Path(self.cfg["environment"]["deploy_config"]).read_text(), self.adapter.spec.policy_type,
                start_update=self.update_index if continue_from else 0,
                parent=self.continuation_parent if continue_from else None,
            )
        probe.update(target_updates=self.checkpoint_schedule.target_update,
                     phase_start_update=self.checkpoint_schedule.start_update)
        self.logger.record("preflight", resumed_from=resumed_from, continued_as_new_phase=bool(continue_from), **probe)
        environment = None
        stage = "checkpoint"
        try:
            self.checkpoint_schedule.acquire()
            if resume and self.checkpoint_schedule.latest().name != f"{self.update_index:06d}":
                raise RuntimeError("A newer checkpoint was committed during resume; retry from checkpoints/last")
            if self.checkpoint_schedule.configure_recovery(
                    self.cfg["checkpointing"]["recovery_every_updates"], self.update_index):
                self.logger.record("recovery_policy_changed", update_index=self.update_index,
                                   recovery_every_updates=self.checkpoint_schedule.recovery_every_updates,
                                   keep_recovery=self.cfg["checkpointing"]["keep_recovery"])
            if not resume:
                self.save_checkpoint({"initial_checkpoint": True, "continued_from": resumed_from})
            else:
                self.checkpoint_schedule.publish()
            target = self.checkpoint_schedule.target_update
            online_evaluation = self.cfg["evaluation"]["at_checkpoints"]
            retry_evaluation = online_evaluation and self.checkpoint_schedule.pinned(self.update_index)
            if self.update_index < target or retry_evaluation:
                stage = "recovery"
                if recovery is not None:
                    self.logger.record("automatic_recovery_runtime", **recovery.prepare())
                if retry_evaluation:
                    # A crash after save or during evaluation resumes the saved
                    # point, retries its evaluation, then collects the next batch.
                    stage = "evaluation"
                    self._evaluate_scheduled_checkpoint()
            if self.update_index < target:
                stage = "environment"
                environment = self._new_environment()
            while self.update_index < target:
                stage = "collection"
                try:
                    rollout = self.collect_rollout(environment)
                except SimulationFault as error:
                    if recovery is None:
                        raise
                    # No optimizer has run for this batch. Keep the fault evidence,
                    # then restore *all* saved state rather than just its weights.
                    fault = {"phase": "collection", "error": repr(error), "traceback": traceback.format_exc(),
                             "simulation_fault": error.details(), "attempted_update": self.update_index,
                             "total_env_steps": self.total_env_steps,
                             "last_complete_checkpoint_update": self.last_saved_update}
                    write_json(self.run_dir / "collection_failure.json", fault)
                    self.logger.record("automatic_recovery_requested", **{k: v for k, v in fault.items()
                                                                          if k != "traceback"})
                    stage = "recovery"
                    checkpoint = self.checkpoint_schedule.latest()
                    budget = recovery.note_fault(error, checkpoint)
                    self._close_environment(environment, suppress_errors=False)
                    environment = None
                    runtime = recovery.rebuild()
                    previous_run = self.run_dir
                    write_json(previous_run / "failure.json", fault)
                    self.resume(checkpoint)
                    self.restored_schedule = self.checkpoint_schedule
                    self.last_saved_update = self.update_index
                    self.last_observation = synthetic_history(self.adapter)
                    self.checkpoint_schedule.publish()
                    self.run_dir = self.logger = None
                    self.create_run(self.cfg["rl"]["algorithm"])
                    (self.run_dir / "checkpoints").symlink_to(self.checkpoint_schedule.directory, target_is_directory=True)
                    (self.run_dir / "evaluation_checkpoints.json").symlink_to(self.checkpoint_schedule.manifest)
                    self.logger.record("automatic_recovery_restored", previous_attempt=str(previous_run),
                                       checkpoint=str(checkpoint), update_index=self.update_index,
                                       total_env_steps=self.total_env_steps, simulation_fault=error.details(),
                                       **budget, **runtime)
                    stage = "environment"
                    environment = self._new_environment()
                    continue
                stage = "update"
                self.update_index += 1
                summary = self.trainer.update(rollout, self.update_index)
                self.logger.record(self.cfg["rl"]["algorithm"] + "_update", update_index=self.update_index,
                                   total_env_steps=self.total_env_steps, **summary)
                if self.cfg["training"]["save_rollouts"]:
                    stage = "checkpoint"
                    save_training_state(self.run_dir / "rollouts" / f"{self.update_index:06d}.pt",
                                        {"policy_version": rollout.policy_version, "transitions": rollout.payload()})
                if self.checkpoint_schedule.due(self.update_index):
                    stage = "checkpoint"
                    self.save_checkpoint()
                del rollout
                if online_evaluation and self.checkpoint_schedule.pinned(self.update_index):
                    stage = "evaluation"
                    self._close_environment(environment)
                    environment = None
                    self._evaluate_scheduled_checkpoint()
                    if self.update_index < target:
                        stage = "environment"
                        environment = self._new_environment()
            stage = "completion"
            manifest = self.checkpoint_schedule.publish()
            if not manifest["complete"]:
                raise RuntimeError("Scheduled update budget ended without all evaluation snapshots")
            write_json(self.run_dir / "completed.json", {
                "updates": self.update_index, "total_env_steps": self.total_env_steps,
                "total_episodes": self.total_episodes, "stop_reason": "evaluation_checkpoint_budget_reached",
                "evaluation_checkpoint_count": len(manifest["checkpoints"]),
                "checkpoint_manifest": str(self.checkpoint_schedule.manifest),
                "phase_start_update": self.checkpoint_schedule.start_update,
            })
            return self.run_dir
        except BaseException as error:
            write_json(self.run_dir / "failure.json", {
                "error": repr(error), "traceback": traceback.format_exc(),
                "attempted_update": self.update_index, "total_env_steps": self.total_env_steps,
                "last_complete_checkpoint_update": self.last_saved_update,
                "resume": str(self.checkpoint_schedule.directory / "last"),
                "continue_from": self.checkpoint_schedule.marker.get("parent", {}).get("training_state"),
                "phase": stage,
                "simulation_fault": error.details() if isinstance(error, SimulationFault) else None,
            })
            self.logger.record("failed", error=repr(error))
            raise
        finally:
            try:
                self._close_environment(environment, suppress_errors=sys.exc_info()[0] is not None)
            finally:
                self.checkpoint_schedule.release()
