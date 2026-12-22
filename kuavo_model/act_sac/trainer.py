"""Monte Carlo Critic warmup followed by one-step SAC with ACT regularization."""

import json
import random
import time
from pathlib import Path
from statistics import mean
from uuid import uuid4

import yaml

from kuavo_data.posttrain.recording import write_json

from . import checkpoint
from .schedule import stages


def output_dir(root, job):
    dest = Path(root).resolve() / (job + "_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
    dest.mkdir(parents=True)
    return dest


def progress(rows, step, plan, k, elapsed):
    minutes, seconds = divmod(round(elapsed * (plan.budget - step) / len(rows)), 60)
    fields = []
    for key in ("critic_loss", "actor_loss", "sac_loss", "act_loss", "temperature_loss"):
        values = [x[key] for x in rows if key in x]
        if values:
            fields.append(f"mean_{key}={mean(values):.7g}")
    print(
        f"{plan.name} Critic steps {step}/{plan.budget}",
        f"Actor {step // k}/{plan.budget // k}" if plan.name == "joint" else "Actor frozen",
        *fields,
        f"ETA={minutes}分{seconds:02d}秒",
        flush=True,
    )


def stage_manifest(plan, cfg, source, round_id):
    t = cfg["training"]
    settings = {
        key: v
        for key, v in t.items()
        if key not in ("resume", "output_dir", "job_name", "save_interval", "log_interval", "device")
    }
    manifest = dict(
        stage=plan.name,
        round=round_id,
        settings=settings,
        budget=plan.budget,
        replay=plan.replay.summary(),
        sampling=cfg["replay"],
        new=sorted(p.name for p in plan.new),
        source=str(source) if source else None,
    )
    return manifest


def optimize(plan, cfg, run, source, meta, resume):
    import torch

    from .sac import Native, Update, collect_base_plans

    t = cfg["training"]
    joint = plan.name == "joint"
    round_id = (meta["round"] if resume else meta["round"] + int(joint)) if meta else 0
    seed = t["seed"] + round_id
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = torch.device(t["device"])
    actor = Native(plan.replay.base, device, plan.replay)
    plans, error = collect_base_plans(actor, plan.replay)
    print("BASE_REPLAY plans", len(plans), "max_abs_error", error, flush=True)
    if meta and meta["stage"] == "joint":
        del actor
        actor = Native(source / "pretrained_model", device, plan.replay)
    update = Update(actor, t)
    if joint:
        update.base_plans = plans
        update.start_actor()
    if meta:
        state = checkpoint.load(source, meta)
        checkpoint.restore(update, state, resume)
        if resume:
            rng.setstate(state["sampler_rng"])
        del state
    start = meta["step"] if resume else 0
    k = t["critic_steps_per_actor_step"]
    batches = plan.batches(rng, t["batch_size"], t["stage"] == "smoke")
    targets = plan.targets(t["gamma"])
    prefix = f"round_{round_id:03d}" if joint else "warmup"
    manifest = stage_manifest(plan, cfg, source, round_id)
    window = []
    stamp = time.monotonic()
    with (run / "updates.jsonl").open("a", buffering=1) as log:
        for i in range(start + 1, plan.budget + 1):
            pairs = next(batches)
            row = dict(
                stage=plan.name,
                round=round_id,
                critic_step=i,
                **update.critic_step(pairs, policy_target=joint, mc_returns=targets),
            )
            if joint and i % k == 0:
                row.update(update.actor_step(pairs))
            log.write(json.dumps(row, allow_nan=False) + "\n")
            window.append(row)
            done = i == plan.budget
            if done or i % t["log_interval"] == 0:
                progress(window, i, plan, k, time.monotonic() - stamp)
                window.clear()
                stamp = time.monotonic()
            if done or i % t["save_interval"] == 0:
                label = prefix if done else f"recovery/{prefix}_step_{i:07d}"
                record = dict(manifest, step=i, complete=done, actor_steps=i // k if joint else 0)
                final = checkpoint.save(run / "checkpoints", label, update, record, rng)
    return final, update


def run(cfg, dry_run=False):
    plans = stages(cfg)
    t = cfg["training"]
    resume = bool(t["resume"])
    source = t["resume"] or cfg["policy"]["initial_checkpoint"]
    meta = None
    if source:
        source, meta = checkpoint.inspect(source, plans[0].replay)
        if resume:
            plans = [
                p
                for p in plans
                if p.name == meta["stage"] or (meta["stage"] == "warmup" and p.name == "joint")
            ]
            if not plans or plans[0].name != meta["stage"]:
                raise ValueError("Resume stage mismatch")
            if meta["complete"]:
                plans = plans[1:]
                resume = False
                if not plans:
                    raise ValueError(
                        "Stage already completed. Use joint and initial_checkpoint to start a new round."
                    )
        elif not meta["complete"]:
            raise ValueError("Use resume for unfinished checkpoints")
    if meta and meta["settings"]["critic_hidden_dims"] != t["critic_hidden_dims"]:
        raise ValueError("Critic architecture differs from checkpoint")
    if resume:
        manifest = stage_manifest(plans[0], cfg, source, meta["round"])
        if any(meta[key] != manifest[key] for key in ("settings", "budget", "replay", "sampling", "new")):
            raise ValueError("Resume requires identical training settings and replay")
    checked = set()
    for p in plans:
        for ep in p.replay.episodes:
            if ep.folder.resolve() in checked:
                continue
            p.replay.observation(ep.steps[0].current)
            for row in ep.steps:
                p.replay.observation(row.after)
            checked.add(ep.folder.resolve())
    if dry_run:
        return
    run_dir = output_dir(t["output_dir"], t["job_name"])
    print("RUN", run_dir, flush=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    for plan in plans:
        source, update = optimize(plan, cfg, run_dir, source, meta, resume)
        source, meta = checkpoint.inspect(source, plan.replay)
        resume = False
        if cfg["evaluation"]["enabled"] and t["stage"] != "smoke":
            from .evaluation import automatic

            automatic(update, plan.replay, source, cfg["evaluation"])
        del update
    write_json(run_dir / "result.json", dict(checkpoint=str(source), stage=meta["stage"]))
    print("PASS_SMOKE" if t["stage"] == "smoke" else "RESULT", source)
