"""Simulation-only ICRA Task1 suite; not a generic real-hardware evaluator."""

from copy import deepcopy
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

import yaml

from .checkpoints.schedule import CheckpointSchedule, atomic_json
from .tasks.registry import require_simulation_deployment


def native_device(device, environment):
    """The native YAML accepts cuda/cpu; select indexed GPUs in the child env."""
    environment = dict(environment)
    if device in (None, "cuda", "cpu"):
        return device, environment
    if isinstance(device, str) and re.fullmatch(r"cuda:[0-9]+", device):
        index = int(device.split(":")[1])
        visible = environment.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            devices = [value.strip() for value in visible.split(",") if value.strip()]
            if index >= len(devices):
                raise ValueError("Native deployment CUDA index is outside CUDA_VISIBLE_DEVICES")
            selected = devices[index]
        else:
            selected = str(index)
        environment["CUDA_VISIBLE_DEVICES"] = selected
        return "cuda", environment
    raise ValueError("Native deployment device must be cpu, cuda or cuda:N")


def parse_native_result(text, episodes, checkpoint):
    loaded = re.findall(r"Model loaded from ([^|\r\n]+)", text)
    loaded = str(Path(loaded[-1].strip()).resolve()) if loaded else None
    outcomes = [(int(index), int(result)) for index, result in re.findall(
        r"Episode (\d+) completed with return code: ([01])", text)]
    diagnostics = [line for line in text.splitlines() if any(marker in line for marker in (
        "Exception during episode", "Traceback (most recent call last):", "Error processing MPC observation:",
    ))]
    valid = (loaded == str(Path(checkpoint).resolve())
             and [index for index, _ in outcomes] == list(range(1, episodes + 1))
             and "Evaluation completed!" in text and not diagnostics)
    return {"valid": valid, "requested_episodes": episodes, "completed_episodes": len(outcomes),
            "successes": sum(result for _, result in outcomes),
            "success_rate": sum(result for _, result in outcomes) / episodes if valid else None,
            "loaded_checkpoint": loaded, "outcomes": outcomes, "diagnostics": diagnostics}


def snapshot_scores(directory, destination, text):
    """Copy ICRA Task1 simulator score files; never interpret these as hardware rewards."""
    if not directory:
        return {"status": "not_configured"}
    directory = Path(directory)
    ends = re.findall(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}).*Episode \d+ completed with return code:", text)
    if not ends:
        return {"status": "no_episode_timestamp"}
    last_episode = datetime.strptime(ends[-1], "%Y-%m-%d %H:%M:%S,%f").astimezone().timestamp()
    latest = directory / "score_task1_last.json"
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            modified = latest.stat().st_mtime
        except OSError:
            # The external launcher may remove/recreate this optional file.
            modified = None
        if modified is not None and modified >= last_episode:
            try:
                shutil.copytree(directory, destination)
                return {"status": "copied", "last_score_modified": modified, "path": str(destination)}
            except OSError as error:
                return {"status": "copy_failed", "error": repr(error)}
        time.sleep(0.1)
    return {"status": "missing_or_stale", "source": str(directory),
            "required_modified_at_or_after": last_episode}


def run_checkpoint_suite(manifest_path, source_repo, *, update_index=None):
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text())
    store = CheckpointSchedule.open(manifest["experiment_root"], manifest["settings"])
    if manifest_path != store.manifest or (update_index is None and not manifest.get("complete")):
        raise ValueError("Evaluate only the completed manifest in its original experiment")
    if any(manifest.get(key) != value for key, value in store.marker.items()):
        raise ValueError("Evaluation manifest differs from the frozen experiment protocol")
    discovered = store.records()
    expected = [{key: row[key] for key in ("update_index", "total_env_steps", "pretrained_path")}
                for row in discovered if row["evaluation_checkpoint"]]
    if manifest["checkpoints"] != expected or (
            update_index is None and len(expected) != store.settings["evaluation_checkpoint_count"]):
        raise ValueError("Frozen evaluation list differs from the committed native snapshots")
    if update_index is not None:
        if type(update_index) is not int or update_index < 1:
            raise ValueError("Select a positive committed checkpoint update")
        expected = [{key: row[key] for key in ("update_index", "total_env_steps", "pretrained_path")}
                    for row in discovered if row["update_index"] == update_index]
        if len(expected) != 1:
            raise ValueError("Selected checkpoint is not a committed validated checkpoint")
    text = Path(manifest["deploy_config"]).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != manifest["deploy_sha256"]:
        raise ValueError("The frozen deployment template changed")
    base = yaml.safe_load(text)
    require_simulation_deployment(base.get("env", {}), "Deferred native checkpoint evaluation")
    destination = store.root / "evaluations"
    destination.mkdir(exist_ok=True)
    # A one-point evaluation must not claim the entire unfinished schedule
    # completed, or overwrite a full-suite summary with a one-row report.
    summary_path = destination / ("summary.json" if update_index is None else f"summary_{update_index:06d}.json")
    manifest_used = "manifest_used.json" if update_index is None else f"manifest_used_{update_index:06d}.json"
    with (destination / ".suite.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another evaluation suite already owns this experiment") from None
        atomic_json(destination / manifest_used, manifest)
        results = []
        for entry in expected:
            index = entry["update_index"]
            checkpoint = Path(entry["pretrained_path"])
            deployment = deepcopy(base)
            deployment["inference"].update(
                pretrained_path=str(checkpoint), policy_type=manifest["policy_type"],
                eval_episodes=manifest["evaluation"]["episodes"],
                seed=manifest["evaluation"]["seed"], start_seed=manifest["evaluation"]["seed"],
            )
            device, environment = native_device(deployment["inference"].get("device"), os.environ)
            if device is not None:
                deployment["inference"]["device"] = device
            serialized = yaml.safe_dump(deployment, sort_keys=False, allow_unicode=True)
            bundle_manifest = checkpoint / "policy_bundle.json"
            bundle_identity = json.loads(bundle_manifest.read_text()) if bundle_manifest.is_file() else None
            identity_text = json.dumps(bundle_identity, sort_keys=True) if bundle_identity is not None else ""
            protocol = hashlib.sha256((serialized + identity_text).encode()).hexdigest()
            checkpoint_output = destination / f"{index:06d}"
            checkpoint_output.mkdir(exist_ok=True)
            report = checkpoint_output / "result.json"
            if report.is_file():
                previous = json.loads(report.read_text())
                if previous.get("valid"):
                    if previous.get("protocol_fingerprint") != protocol:
                        raise ValueError("A completed evaluation uses a different protocol")
                    results.append(previous)
                    print(f"SKIP completed native evaluation: {index:06d}", flush=True)
                    continue
            attempt = checkpoint_output / ("attempt_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6])
            attempt.mkdir()
            atomic_json(attempt / "manifest_used.json", manifest)
            config_path = attempt / "deploy_config_used_total.yaml"
            config_path.write_text(f"# Evaluated checkpoint: {checkpoint}\n" + serialized)
            log = attempt / "console.log"
            command = [sys.executable, "-B", "-u", "-m", "post_training.sim_native_evaluation_worker",
                       "--source-repo", str(source_repo), "--config", str(config_path)]
            if bundle_identity is not None and bundle_identity["kind"] == "residual":
                command.append("--residual-rl")
            print(f"EVALUATING {index:06d}: {log}", flush=True)
            started = time.monotonic()
            timed_out = False
            with log.open("wb") as stream:
                try:
                    process = subprocess.run(command, cwd=attempt, stdout=stream, stderr=subprocess.STDOUT,
                                             timeout=manifest["evaluation"]["checkpoint_timeout_seconds"], env=environment)
                    returncode = process.returncode
                except subprocess.TimeoutExpired:
                    # subprocess.run kills and waits for its own worker. No
                    # ROS service or external simulator process is restarted.
                    timed_out = True
                    returncode = -9
            native_text = log.read_text(errors="replace")
            result = parse_native_result(native_text, manifest["evaluation"]["episodes"], checkpoint)
            result.update(update_index=index, protocol_fingerprint=protocol, console_log=str(log),
                          elapsed_seconds=time.monotonic() - started, process_returncode=returncode,
                          timed_out=timed_out)
            if bundle_identity is not None:
                result.update(policy_kind=bundle_identity["kind"], entropy_kind=bundle_identity["entropy_kind"],
                              residual_rl=bundle_identity["actor_config"]["rl"]["residual_rl"],
                              algorithm=bundle_identity["actor_config"]["rl"]["algorithm"],
                              actor_sha256=bundle_identity["weights_sha256"])
            result["valid"] = result["valid"] and returncode == 0 and not timed_out
            if not result["valid"]:
                result["success_rate"] = None
            if result["valid"]:
                result["score_snapshot"] = snapshot_scores(
                    manifest["evaluation"]["score_directory"], attempt / "simulator_scores", native_text
                )
            atomic_json(attempt / "result.json", result)
            atomic_json(report, result)
            results.append(result)
            summary = {"complete": len(results) == len(expected) and all(row["valid"] for row in results),
                       "scope": "suite" if update_index is None else "checkpoint",
                       "training_complete": bool(manifest.get("complete")),
                       "experiment_id": manifest["experiment_id"], "results": results}
            atomic_json(summary_path, summary)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            if not result["valid"]:
                raise RuntimeError(f"Native evaluation {index:06d} did not complete all episodes; inspect {log}. Rerun the suite to retain completed results and retry this checkpoint.")
        atomic_json(summary_path, {
            "complete": True, "scope": "suite" if update_index is None else "checkpoint",
            "training_complete": bool(manifest.get("complete")),
            "experiment_id": manifest["experiment_id"], "results": results,
        })
    return summary_path
