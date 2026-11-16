"""Build durable BPPO episode metadata from a LeRobot dataset and audited sources."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

FIELDS = ("episode_index", "episode_length", "left_command_open_frame", "left_stable_open_frame",
          "right_command_open_frame", "right_stable_open_frame", "terminal_frame", "terminal_reward", "label_semantics")
SCHEMA = "lerobot-bppo-flywheel-v1"


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_episodes(root):
    """Fingerprint BPPO state/action sequences, independent of merged episode indices."""
    import pyarrow.parquet as pq
    root = Path(root).expanduser().resolve(strict=True)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    columns = ["episode_index", "frame_index", "observation.state", "action"]
    frames = {}
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise ValueError(f"No parquet files in {root / 'data'}")
    for path in files:
        table = pq.read_table(path, columns=columns)
        for row in table.to_pylist():
            ep, frame = int(row["episode_index"]), int(row["frame_index"])
            frames.setdefault(ep, []).append((frame, row["observation.state"], row["action"]))
    expected = int(info["total_episodes"])
    if set(frames) != set(range(expected)):
        raise ValueError("Dataset episodes are missing or non-contiguous")
    if sum(map(len, frames.values())) != int(info["total_frames"]):
        raise ValueError("Dataset frame count does not match metadata")
    result = {}
    for ep, rows in frames.items():
        rows.sort(key=lambda row: row[0])
        if [row[0] for row in rows] != list(range(len(rows))):
            raise ValueError(f"Invalid frame indices in episode {ep}")
        digest = hashlib.sha256()
        for frame, state, action in rows:
            digest.update(json.dumps([frame, state, action], separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode("utf-8"))
            digest.update(b"\n")
        result[ep] = {"length": len(rows), "state_action_sha256": digest.hexdigest()}
    return info, result


def _load_release_module(repo):
    path = Path(repo).resolve(strict=True) / "kuavo_model/rl100_bridge/dp_nodepth/bppo/tasks/icra_task1/release_terminal.py"
    spec = importlib.util.spec_from_file_location("flywheel_release_terminal", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _classify(meta):
    # Same acceptance semantics as the repository's flywheel inventory.
    inspection = meta.get("bag_inspection") or {}
    if (meta.get("rosbag_exit_code") != 0 or meta.get("error") or meta.get("recording_error")
            or meta.get("cleanup_error") or meta.get("bag_error") or not inspection.get("counts")
            or inspection.get("missing_required_topics") is None or inspection.get("missing_required_topics")
            or not inspection.get("types") or inspection.get("type_mismatches") is None
            or inspection.get("type_mismatches")):
        return "invalid"
    if meta.get("success") is True and meta.get("stop_reason") == "success" and meta.get("candidate_for_review") is True:
        return "success"
    if meta.get("success") is False and meta.get("stop_reason") == "time_limit":
        return "timeout"
    return "invalid"


def write_bundle(out, episodes, dataset_info, provenance):
    out = Path(out).expanduser().absolute()
    out.mkdir(parents=True, exist_ok=False)
    ordered = sorted(episodes, key=lambda item: item["episode_index"])
    exclusions = [e["episode_index"] for e in ordered if e["annotation"] is None]
    records = [e["annotation"] for e in ordered if e["annotation"] is not None]
    bundle = {"schema": SCHEMA, "dataset": dataset_info, "provenance": provenance, "episodes": ordered}
    (out / "metadata.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    csv_path = out / "reward_annotations.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(records)
    audit = {"dataset_total_episodes": len(ordered), "labeled_episodes": len(records),
             "excluded_episode_indices": exclusions, "reason": "Unlabeled or truncated episodes", "schema": SCHEMA}
    Path(str(csv_path) + ".exclusions.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"BPPO metadata: {out}; labeled={len(records)} excluded={exclusions}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--repo-root", required=True, help="LeTools-Learning checkout containing release_terminal.py")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mapping", help="Existing verified conversion mapping CSV, while bags still exist")
    mode.add_argument("--expert-success", action="store_true", help="Explicitly attest all expert episodes are successful")
    parser.add_argument("--conversion-log", help="Complete original converter log (required with --mapping)")
    parser.add_argument("--sources", help="Original converter sources CSV (required with --mapping)")
    parser.add_argument("--timeout-as-terminal", action="store_true", help="Explicitly model timeouts as zero-reward terminals")
    parser.add_argument("--output", required=True, help="New output directory")
    args = parser.parse_args()
    root = Path(args.dataset_root).expanduser().resolve(strict=True)
    info, fingerprints = dataset_episodes(root)
    sources = {}
    if args.expert_success:
        sources = {ep: {"source": "expert_success", "outcome": "expert_success", "bag": None}
                   for ep in fingerprints}
    else:
        if not args.conversion_log or not args.sources:
            parser.error("--mapping requires --conversion-log and --sources for independent verification")
        mapping = Path(args.mapping).expanduser().resolve(strict=True)
        converter_log = Path(args.conversion_log).expanduser().resolve(strict=True)
        sources_file = Path(args.sources).expanduser().resolve(strict=True)
        map_tool = Path(args.repo_root).resolve(strict=True) / "kuavo_data/flywheel/conversion_map.py"
        with tempfile.TemporaryDirectory(prefix="flywheel_mapping_verify_") as temporary:
            rebuilt = Path(temporary) / "mapping.csv"
            subprocess.run([sys.executable, str(map_tool), "--conversion-log", str(converter_log),
                            "--sources", str(sources_file), "--dataset-root", str(root),
                            "--output", str(rebuilt)], check=True)
            with mapping.open(newline="", encoding="utf-8") as left, rebuilt.open(newline="", encoding="utf-8") as right:
                if list(csv.DictReader(left)) != list(csv.DictReader(right)):
                    raise ValueError("Mapping differs from independently verified converter log and sources")
        with mapping.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not {"episode_index", "source", "bag_path", "metadata_path"} <= set(reader.fieldnames or []):
                raise ValueError("Mapping missing required columns")
            rows = list(reader)
        seen = set()
        for row in rows:
            ep = int(row["episode_index"])
            if ep in sources or ep not in fingerprints:
                raise ValueError(f"Duplicate or out-of-range episode: {ep}")
            bag = Path(row["bag_path"]).expanduser().resolve(strict=True)
            if not bag.is_file() or not bag.stat().st_size or bag in seen:
                raise ValueError(f"Missing, empty or duplicate bag: {bag}")
            seen.add(bag)
            source = row["source"]
            metadata = None
            if source == "expert_success":
                if row["metadata_path"].strip():
                    raise ValueError("Expert mapping must not specify flywheel metadata")
                outcome = "expert_success"
            elif source == "flywheel":
                meta_path = Path(row["metadata_path"]).expanduser().resolve(strict=True)
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                if Path(metadata["bag"]).expanduser().resolve(strict=True) != bag:
                    raise ValueError(f"Metadata bag mismatch: {meta_path}")
                outcome = _classify(metadata)
                if outcome == "invalid":
                    raise ValueError(f"Invalid flywheel metadata: {meta_path}")
            else:
                raise ValueError(f"Unsupported source: {source}")
            sources[ep] = {"source": source, "outcome": outcome,
                           "bag": {"original_path": str(bag), "size": bag.stat().st_size,
                                   "sha256": sha256_file(bag)},
                           "collection_metadata": metadata}
        if set(sources) != set(fingerprints):
            raise ValueError("Mapping must cover every episode")
    release = _load_release_module(args.repo_root)
    timeouts = {ep for ep, source in sources.items() if source["outcome"] == "timeout"}
    records, _ = release.build_release_terminal_records(root, state_dim=16, action_dim=16,
        left_gripper_index=7, right_gripper_index=15, stable_open_frames=3, excluded_episodes=timeouts)
    by_ep = {int(row["episode_index"]): dict(row) for row in records}
    episodes = []
    for ep, fingerprint in fingerprints.items():
        row = by_ep.get(ep)
        if ep in timeouts and args.timeout_as_terminal:
            row = {field: "" for field in FIELDS}
            row.update(episode_index=ep, episode_length=fingerprint["length"],
                       terminal_frame=fingerprint["length"] - 1, terminal_reward=0.0,
                       label_semantics=release.FAILURE_LABEL_SEMANTICS)
        if ep not in timeouts and row is None:
            raise ValueError(f"Missing success annotation for episode {ep}")
        episodes.append({"episode_index": ep, **fingerprint, **sources[ep],
                         "termination": "truncated" if ep in timeouts else "success",
                         "timeout_as_terminal": ep in timeouts and args.timeout_as_terminal,
                         "annotation": row})
    signature = {"fps": info["fps"], "features": info["features"], "total_episodes": info["total_episodes"]}
    write_bundle(args.output, episodes, signature, {"dataset_root_at_extraction": str(root),
                 "mapping": str(Path(args.mapping).absolute()) if args.mapping else None,
                 "mapping_sha256": sha256_file(args.mapping) if args.mapping else None,
                 "conversion_log_sha256": sha256_file(args.conversion_log) if args.mapping else None,
                 "sources_sha256": sha256_file(args.sources) if args.mapping else None})


if __name__ == "__main__":
    main()
