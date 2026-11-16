"""Merge BPPO sidecars against an already merged LeRobot dataset without raw bags."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from bppo_metadata import SCHEMA, dataset_episodes, sha256_file, write_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs=2, action="append", required=True,
                        metavar=("DATASET_ROOT", "METADATA_JSON"))
    parser.add_argument("--merged-dataset-root", required=True)
    parser.add_argument("--output", required=True, help="New output directory")
    args = parser.parse_args()
    if len(args.source) < 2:
        parser.error("At least two --source pairs are required")

    lookup = {}
    provenance = []
    reference_info = None
    for dataset_path, metadata_path in args.source:
        dataset = Path(dataset_path).expanduser().resolve(strict=True)
        sidecar_path = Path(metadata_path).expanduser().resolve(strict=True)
        bundle = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if bundle.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported metadata schema: {sidecar_path}")
        info, fingerprints = dataset_episodes(dataset)
        signature = bundle["dataset"]
        if (info["fps"] != signature["fps"] or info["features"] != signature["features"]
                or int(info["total_episodes"]) != int(signature["total_episodes"])):
            raise ValueError(f"Dataset schema changed: {dataset}")
        if reference_info is None:
            reference_info = info
        elif info["fps"] != reference_info["fps"] or info["features"] != reference_info["features"]:
            raise ValueError("Source datasets have different fps or features")
        episodes = bundle["episodes"]
        if len(episodes) != len(fingerprints) or {e["episode_index"] for e in episodes} != set(fingerprints):
            raise ValueError(f"Invalid metadata episode coverage: {sidecar_path}")
        for episode in episodes:
            index = episode["episode_index"]
            fingerprint = fingerprints[index]
            if episode["length"] != fingerprint["length"] or episode["state_action_sha256"] != fingerprint["state_action_sha256"]:
                raise ValueError(f"Source data mismatch: {dataset} episode {index}")
            annotation = episode["annotation"]
            if annotation is not None and (int(annotation["episode_index"]) != index
                    or int(annotation["episode_length"]) != fingerprint["length"]):
                raise ValueError(f"Annotation mismatch: {dataset} episode {index}")
            outcome = episode.get("outcome")
            if outcome == "timeout":
                if episode.get("termination") != "truncated":
                    raise ValueError(f"Missing truncation semantics: {dataset} episode {index}")
                if annotation is not None:
                    if (not episode.get("timeout_as_terminal")
                            or int(annotation["terminal_frame"]) != fingerprint["length"] - 1
                            or float(annotation["terminal_reward"]) != 0.0
                            or annotation["label_semantics"] != "icra_task1_failure_fixed_horizon_terminal"):
                        raise ValueError(f"Invalid timeout annotation: {dataset} episode {index}")
            elif outcome in ("success", "expert_success"):
                if annotation is None or episode.get("termination") != "success":
                    raise ValueError(f"Missing success annotation: {dataset} episode {index}")
                terminal = int(annotation["terminal_frame"])
                if (float(annotation["terminal_reward"]) != 1.0
                        or annotation["label_semantics"] != "icra_task1_all_success_later_stable_gripper_release"
                        or terminal != max(int(annotation["left_stable_open_frame"]),
                                           int(annotation["right_stable_open_frame"]))
                        or not 0 <= terminal < fingerprint["length"] - 1):
                    raise ValueError(f"Invalid success annotation: {dataset} episode {index}")
            else:
                raise ValueError(f"Invalid outcome: {dataset} episode {index}")
            key = fingerprint["state_action_sha256"]
            if key in lookup:
                raise ValueError("Ambiguous identical state/action episodes; cannot prove unique mapping")
            lookup[key] = (dataset, copy.deepcopy(episode))
        provenance.append({"dataset": str(dataset), "metadata": str(sidecar_path),
                           "metadata_sha256": sha256_file(sidecar_path)})

    merged = Path(args.merged_dataset_root).expanduser().resolve(strict=True)
    info, merged_fingerprints = dataset_episodes(merged)
    if info["fps"] != reference_info["fps"] or info["features"] != reference_info["features"]:
        raise ValueError("Merged dataset fps or features differ from sources")
    if len(merged_fingerprints) != len(lookup):
        raise ValueError("Merged episode count differs from sources")
    output_episodes = []
    consumed = set()
    for index, fingerprint in sorted(merged_fingerprints.items()):
        key = fingerprint["state_action_sha256"]
        if key not in lookup or key in consumed:
            raise ValueError(f"No unique matching source for merged episode {index}")
        consumed.add(key)
        dataset, episode = lookup[key]
        if episode["length"] != fingerprint["length"]:
            raise ValueError(f"Frame count mismatch for merged episode {index}")
        old_index = episode["episode_index"]
        episode["parent_episode"] = {"dataset": str(dataset), "episode_index": old_index}
        episode["episode_index"] = index
        if episode["annotation"] is not None:
            episode["annotation"]["episode_index"] = index
        output_episodes.append(episode)
    signature = {"fps": info["fps"], "features": info["features"], "total_episodes": info["total_episodes"]}
    write_bundle(args.output, output_episodes, signature,
                 {"merged_dataset_root": str(merged), "sources": provenance,
                  "matching": "unique per-episode state/action/frame-index SHA256"})


if __name__ == "__main__":
    main()
