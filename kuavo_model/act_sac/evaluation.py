"""Score the actual sent commands with a saved Critic, independent of behavior weights."""

from pathlib import Path

import numpy as np

from kuavo_data.posttrain.dataset import Replay
from kuavo_data.posttrain.recording import write_json

from . import checkpoint


def render(actor, critic, inputs, episodes, dest, options):
    import torch

    from .visualization import camera_panel, encode_video, find_ffmpeg

    dest.mkdir(parents=True, exist_ok=False)
    encoder = find_ffmpeg() if options["save_video"] else None
    with torch.inference_mode():
        for number, ep in enumerate(episodes, 1):
            parts = []
            # The plot needs the full Q curve. Keep only the resized panels for this episode.
            panels = []
            for start in range(0, len(ep.steps), 8):
                rows = ep.steps[start : start + 8]
                observations = [actor.replay.observation(r.current) for r in rows]
                if encoder:
                    panels.extend(camera_panel(raw) for raw in observations)
                obs = actor.prepare(observations)
                del observations
                actions = inputs.normalized_action(inputs.tensor([r.action for r in rows]))
                parts.append(critic(obs, actions, inputs.context(rows)).cpu().numpy())
            q = np.concatenate(parts)
            ns = np.array([row.command_started_ns for row in ep.steps], dtype=np.int64)
            if np.any(np.diff(ns) < 0) or not np.isfinite(q).all():
                raise ValueError(f"Bad trace: {ep.folder}")
            trace = dict(
                episode=ep.folder.name,
                outcome=ep.outcome,
                fps=actor.replay.rate,
                elapsed_s=((ns - ns[0]) / 1e9).tolist(),
                reward=[r.reward for r in ep.steps],
                critics={
                    "Critic": dict(q1=q[:, 0].tolist(), q2=q[:, 1].tolist(), q_min=q.min(axis=1).tolist())
                },
            )
            if options["save_trace"]:
                write_json(dest / (ep.folder.name + ".trace.json"), trace)
            if encoder:
                encode_video(dest / (ep.folder.name + ".mp4"), panels, trace, encoder)
            print(f"REVIEW {number}/{len(episodes)} {ep.folder.name} {ep.outcome}", flush=True)


def automatic(update, replay, source, options):
    selected = []
    for label in ("success", "failure"):
        matches = [ep for ep in replay.episodes if ep.outcome == label]
        selected.extend(matches[: options["num_" + label]])
    if selected:
        render(update.actor, update.critic, update, selected, source / "critic_review", options)


def run(cfg, dry_run=False):
    opt = cfg["evaluation"]
    folders = []
    for key in ("episode_dirs", "dataset_dirs"):
        if not isinstance(opt[key], list):
            raise ValueError(f"Expected a list in {key}")
        for path in opt[key]:
            root = Path(path).resolve(strict=True)
            if key == "episode_dirs" and not (root / "metadata.json").is_file():
                raise ValueError(f"Missing episode: {root}")
            folders.append(root)
    if not folders:
        raise ValueError("Select episode_dirs or dataset_dirs")
    replay = Replay(Path(opt["base_checkpoint"]).resolve(strict=True), folders, review=True)
    if not replay.episodes:
        raise ValueError("No complete episodes to review")
    missing = set(map(lambda x: Path(x).resolve(), opt["episode_dirs"])) - {
        ep.folder.resolve() for ep in replay.episodes
    }
    if missing:
        raise ValueError(f"Incomplete episodes: {missing}")
    source, meta = checkpoint.inspect(opt["checkpoint"], replay)
    print("REVIEW", source, len(replay.episodes), "episodes", flush=True)
    if dry_run:
        replay.verify_frames()
        return
    import torch

    from .sac import CriticInputs, Native, TwinQ
    from .trainer import output_dir

    device = torch.device(opt["device"])
    actor = Native(replay.base, device, replay)
    critic = TwinQ(actor, meta["settings"]["critic_hidden_dims"])
    critic.load_state_dict(checkpoint.load(source, meta)["critic"])
    critic.to(device).eval()
    dest = output_dir(opt["output_dir"], source.name)
    write_json(
        dest / "review.json",
        dict(checkpoint=str(source), episodes=[str(ep.folder) for ep in replay.episodes]),
    )
    render(actor, critic, CriticInputs(actor), replay.episodes, dest / "critic_review", opt)
    print("RESULT", dest)
