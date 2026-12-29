"""Select whole episodes, budget physical control steps and sample within episodes."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

from kuavo_data.posttrain.dataset import Replay, discounted_return


@dataclass
class Stage:
    name: str
    replay: Replay
    budget: int
    new: set
    sampling: str
    ratio: float

    def success_episodes(self):
        # Reference plans and Actor sampling must cover the same complete episodes.
        return [ep for ep in self.replay.episodes if ep.outcome == "success"]

    def success_batches(self, rng, size):
        # Uniform over transitions from successful episodes, including intermediate rewards of zero.
        pool = [(step, None) for ep in self.success_episodes() for step in ep.steps]
        if not pool:
            raise ValueError("Success-only Actor needs at least one successful episode")
        while True:
            yield rng.sample(pool, size) if len(pool) >= size else rng.choices(pool, k=size)

    def batches(self, rng, size, smoke):
        all_rows = []
        new = []
        old = []

        for ep in self.replay.episodes:
            rows = ep.steps
            pairs = [(row, rows[i + 1] if not row.done else None) for i, row in enumerate(rows)]
            all_rows.extend(pairs)
            (new if ep.folder.resolve() in self.new else old).extend(pairs)

        def sample(pool, n):
            return rng.sample(pool, n) if len(pool) >= n else rng.choices(pool, k=n)

        while True:
            if self.sampling == "mixed":
                n = round(size * self.ratio)
                pairs = sample(new, n) + sample(old, size - n)
                rng.shuffle(pairs)
            else:
                pairs = sample(all_rows, size)
            if smoke:
                pairs[0] = rng.choice(self.replay.episodes).steps[-1], None
                if size > 1:
                    pairs[1] = all_rows[0]
            yield pairs

    def targets(self, gamma):
        if self.name != "warmup":
            return None
        result = {}
        for ep in self.replay.episodes:
            g = discounted_return([row.reward for row in ep.steps], gamma)
            result.update((row.current, v) for row, v in zip(ep.steps, g, strict=True))
        return result


def contract(replay):
    return dict(
        base_files=replay.fingerprints,
        limits=[x.tolist() for x in replay.limits],
        prompt=replay.prompt,
        rate=replay.rate,
    )


def stages(cfg):
    t, policy, ds, opt = cfg["training"], cfg["policy"], cfg["dataset"], cfg["replay"]
    stage = t["stage"]
    if policy["type"] != "act" or stage not in ("warmup", "joint", "full", "smoke"):
        raise ValueError("Expected ACT and stage warmup, joint, full or smoke")
    if not re.fullmatch(r"[\w.-]+", t["job_name"]):
        raise ValueError("Invalid job name")
    for k in ("batch_size", "log_interval", "save_interval", "critic_steps_per_actor_step"):
        if type(t[k]) is not int or t[k] < 1:
            raise ValueError(f"{k} must be a positive integer")
    for k in (
        "critic_utd",
        "actor_lr",
        "critic_lr",
        "temperature_lr",
        "grad_clip_norm",
        "temperature_init",
        "arm_reference_deg",
        "gripper_reference",
        "arm_noise_cap_rad",
        "gripper_noise_cap",
    ):
        if not math.isfinite(t[k]) or t[k] <= 0:
            raise ValueError(f"Invalid {k}")
    if not (0 <= t["gamma"] <= 1 and 0 < t["tau"] <= 1 and 0 <= t["act_loss_weight"] < math.inf):
        raise ValueError("Invalid gamma, tau or act_loss_weight")
    for key, limits in (("arm_std_rad", "arm_std_range_rad"), ("gripper_std", "gripper_std_range")):
        low, high = t[limits]
        if not 0 < low <= t[key] <= high < math.inf:
            raise ValueError(f"Invalid {key} or {limits}")
    if type(opt.get("actor_success_only", False)) is not bool:
        raise ValueError("replay.actor_success_only must be a YAML boolean")
    if opt["sampling"] not in ("uniform", "new_only", "mixed") or opt["budget_source"] not in ("all", "new"):
        raise ValueError("Invalid replay options")
    if policy["initial_checkpoint"] and (t["resume"] or stage != "joint"):
        raise ValueError("initial_checkpoint is for a new joint round only. Clear it for resume.")
    if stage == "joint" and not (policy["initial_checkpoint"] or t["resume"]):
        raise ValueError("Set initial_checkpoint to a warmup or previous joint checkpoint")
    base = Path(policy["base_checkpoint"]).resolve(strict=True)
    root = Path(ds["root"]).resolve(strict=True)

    def paths(key):
        if not isinstance(ds[key], list):
            raise ValueError(f"Expected a list in {key}")
        return [(root / p).resolve(strict=True) for p in ds[key]]

    result = []
    if stage != "joint":
        warm = Replay(base, paths("warmup_dirs"))
        steps = warm.summary()["steps"]
        result.append(
            Stage(
                "warmup", warm, 2 if stage == "smoke" else int(steps * t["critic_utd"]), set(), "uniform", 0
            )
        )
    if stage != "warmup":
        smoke = stage == "smoke"
        mode = "uniform" if smoke else opt["sampling"]
        replay = warm if smoke else Replay(base, paths("new_dirs" if mode == "new_only" else "replay_dirs"))
        if result and contract(result[0].replay) != contract(replay):
            raise ValueError("Warmup and joint data contracts differ")
        new = set()
        steps = replay.summary()["steps"]
        if not smoke and (mode == "mixed" or opt["budget_source"] == "new"):
            subset = replay if mode == "new_only" else Replay(base, paths("new_dirs"))
            new = {ep.folder.resolve() for ep in subset.episodes}
            if not new.issubset({ep.folder.resolve() for ep in replay.episodes}):
                raise ValueError("new_dirs must be in replay_dirs")
            if opt["budget_source"] == "new":
                steps = subset.summary()["steps"]
            if mode == "mixed" and (
                len(new) == len(replay.episodes)
                or not 0 < round(opt["new_ratio"] * t["batch_size"]) < t["batch_size"]
            ):
                raise ValueError(
                    "mixed requires non-empty old and new partitions and at least one sample each"
                )
        budget = t["critic_steps_per_actor_step"] if smoke else int(steps * t["critic_utd"])
        result.append(Stage("joint", replay, budget, new, mode, opt["new_ratio"]))
    for p in result:
        if p.budget < 1:
            raise ValueError("No updates budgeted. Check critic_utd and dataset size.")
        count = p.budget // t["critic_steps_per_actor_step"] if p.name == "joint" else 0
        if p.name == "joint" and opt.get("actor_success_only"):
            eligible_steps = sum(len(ep.steps) for ep in p.success_episodes())
            print(f"Actor success only, available transitions={eligible_steps}")
            if not eligible_steps:
                raise ValueError("No successful episodes for Actor. Check replay_dirs.")
        if p.name == "joint" and not count:
            raise ValueError("Joint budget too small for one Actor step")
        print(
            f"{p.name} episodes={len(p.replay.episodes)} steps={p.replay.summary()['steps']} critic={p.budget} actor={count}"
        )
    return result
