"""Publish complete checkpoints and keep interrupted output out of last."""

import shutil
import tempfile
from pathlib import Path

import yaml

from kuavo_data.posttrain.dataset import ARMS, GRIP, bundle_fingerprints
from kuavo_data.posttrain.recording import read_json, write_json

from .schedule import contract


def staged_manifest(folder, replay):
    """Adapt a completed pre-integration run, without modifying its files."""
    original = read_json(folder / "warmup_manifest.json")
    report = read_json(folder / "report.json")
    if original["data"]["base_files"] != replay.fingerprints or replay.coeff is not None:
        raise ValueError("Legacy checkpoint requires its original queue ACT and processors")
    if original["config"].get("critic_warmup_target") != "monte_carlo":
        raise ValueError("Expected a Monte Carlo warmup")
    if report["stage"] == "joint":
        if report["target"] != "one_step_sac_with_logged_queue" or report.get("actor_gate_stopped"):
            raise ValueError("Expected a completed one-step SAC round")
        files = bundle_fingerprints(folder / "pretrained_model")
        if report["export"]["model_sha256"] != files["model.safetensors"] or any(
            files.get(k) != v for k, v in replay.fingerprints.items() if k.startswith("policy_")
        ):
            raise ValueError("Legacy export changed")
    print(
        "Legacy checkpoint: verify recorded action limits, control rate and task prompt against the original data."
    )
    return dict(
        stage=report["stage"],
        round=report.get("joint_round", int(report["stage"] == "joint")),
        complete=True,
        step=report["critic_updates"],
        budget=report["critic_budget"],
        settings=original["config"],
        legacy_manifest=original,
    )


def inspect(path, replay):
    folder = Path(path).resolve(strict=True)
    if not (folder / "training_state.pt").is_file():
        raise FileNotFoundError(folder / "training_state.pt")
    if not (folder / "manifest.json").is_file() and (folder / "warmup_manifest.json").is_file():
        return folder, staged_manifest(folder, replay)
    meta = read_json(folder / "manifest.json")
    if (
        meta["stage"] not in ("warmup", "joint")
        or not 1 <= meta["step"] <= meta["budget"]
        or meta["complete"] != (meta["step"] == meta["budget"])
    ):
        raise ValueError("Invalid checkpoint stage or step count")
    if meta["contract"] != contract(replay):
        raise ValueError("Reference ACT, prompt, rate or limits changed")
    if meta["stage"] == "joint" and bundle_fingerprints(folder / "pretrained_model") != meta["actor_files"]:
        raise ValueError("Exported Actor files differ from the checkpoint")
    return folder, meta


def load(folder, meta):
    import torch

    state = torch.load(folder / "training_state.pt", map_location="cpu", weights_only=True)
    if "legacy_manifest" in meta:
        if (
            state["manifest"] != meta["legacy_manifest"]
            or state["stage"] != meta["stage"]
            or state["critic_steps"] != meta["step"]
            or meta["step"] != meta["budget"]
        ):
            raise ValueError("Inconsistent legacy training state")
        return state
    if state["manifest"] != meta:
        raise ValueError("Inconsistent checkpoint metadata")
    return state


def restore(update, state, resume):
    import torch

    update.critic.load_state_dict(state["critic"])
    update.target.load_state_dict(state["target_critic"])
    update.critic_opt.load_state_dict(state["critic_optimizer"])
    if not resume:
        for group in update.critic_opt.param_groups:
            group["lr"] = update.cfg["critic_lr"]
    if "actor_optimizer" in state:
        update.actor_opt.load_state_dict(state["actor_optimizer"])
        update.alpha_opt.load_state_dict(state["alpha_optimizer"])
        if not resume:
            for group in update.actor_opt.param_groups:
                group["lr"] = update.cfg["actor_lr"]
            for group in update.alpha_opt.param_groups:
                group["lr"] = update.cfg["temperature_lr"]
        with torch.no_grad():
            update.log_alpha.copy_(state["log_alpha"])
            update.log_std.copy_(state["log_std"])
    if resume:
        torch.set_rng_state(state["cpu_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], update.device)


def save(root, name, update, meta, rng):
    import torch

    from .sac import verify_export

    root.mkdir(exist_ok=True, parents=True)
    final = root / name
    final.parent.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".pending_", dir=root))
    actor = update.actor
    replay = actor.replay
    meta = dict(meta, contract=contract(replay))
    state = dict(
        critic=update.critic.state_dict(),
        target_critic=update.target.state_dict(),
        critic_optimizer=update.critic_opt.state_dict(),
        cpu_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(update.device)
        if torch.device(update.device).type == "cuda"
        else None,
        sampler_rng=rng.getstate(),
    )
    if meta["stage"] == "joint":
        state.update(
            actor_optimizer=update.actor_opt.state_dict(),
            alpha_optimizer=update.alpha_opt.state_dict(),
            log_alpha=update.log_alpha.detach(),
            log_std=update.log_std.detach(),
        )
        export = tmp / "pretrained_model"
        actor.policy.save_pretrained(export)
        for key in replay.fingerprints:
            if key.startswith("policy_"):
                shutil.copyfile(replay.base / key, export / key)
        meta["actor_files"] = bundle_fingerprints(export)
        if meta["complete"]:
            with torch.random.fork_rng(
                devices=[torch.cuda.current_device() if update.device.index is None else update.device.index]
                if update.device.type == "cuda"
                else []
            ):
                meta["export"] = verify_export(actor, export, replay)
            print("EXPORT", meta["export"])
            source = Path(__file__).resolve().parents[2] / "configs/deploy/deploy_act_posttrain.yaml"
            rollout = yaml.safe_load(source.read_text())
            rollout["inference"].update(
                pretrained_path=str(final / "pretrained_model"), task_prompt=replay.prompt
            )
            rollout["env"].update(
                limits=dict(
                    joint_q=dict(
                        min=replay.limits[0][ARMS].tolist(),
                        max=replay.limits[1][ARMS].tolist(),
                    ),
                    gripper=dict(min=replay.limits[0][GRIP].tolist(), max=replay.limits[1][GRIP].tolist()),
                ),
                image_size=list(reversed(replay.shapes["observation.images.head_cam_h"][1:])),
            )
            (tmp / "rollout.yaml").write_text(yaml.safe_dump(rollout, sort_keys=False, allow_unicode=True))
    torch.save(dict(state, manifest=meta), tmp / "training_state.pt")
    write_json(tmp / "manifest.json", meta)
    tmp.rename(final)
    link = root / ".last"
    link.symlink_to(name, target_is_directory=True)
    link.replace(root / "last")
    print("CHECKPOINT", final, flush=True)
    return final
