"""Simulation-only recovery and deferred evaluation of owned Docker simulators."""

from datetime import datetime
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import uuid

from .environments.sim_faults import SimulationFault
from .environments.sim_parallel_pool import LABEL, cpu_set, inspect_worker, load_runtime, worker_environment
from .environments.simulation_runtime import argument_parser, checked_owner, docker, source_fingerprint, stop_runtime
from .tasks.registry import require_simulation
from .common.parallel import PARALLEL_ENV_COUNTS


def creation_options(path, root):
    """Read trusted operator argv as arguments, never as an executable command."""
    values = json.loads(Path(path).read_text())
    if isinstance(values, dict):
        values = values.get("argv") or values.get("command")
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError("Simulator creation file must contain a JSON argv list")
    entries = [i for i, value in enumerate(values) if Path(value).name == "manage_post_training_simulators.py"]
    if len(entries) != 1 or any(value in {"-h", "--help"} for value in values):
        raise ValueError("Expected one simulator management create entry")
    arguments = values[entries[0] + 1:]
    options = argument_parser().parse_args(arguments)
    if options.action != "create" or options.runtime_root.expanduser().resolve() != Path(root).resolve():
        raise ValueError("Recovery must recreate the same runtime path")
    return options, arguments


def _checked_group(root, creation_file, num_envs, *, inference_env=None):
    """Read and validate the entire group before adoption or replacement."""
    root = Path(root).resolve(strict=True)
    options, arguments = creation_options(creation_file, root)
    owner = checked_owner(root, inference_env=inference_env)
    if (not owner.get("complete") or len(owner["workers"]) != num_envs
            or len(options.cpus) != num_envs
            or shlex.split(options.docker_command) != owner["docker_command"]
            or options.simulator_workspace.expanduser().resolve() != Path(owner["source_workspace"]).resolve()
            or source_fingerprint(Path(owner["source_package"])) != owner["source_fingerprint"]
            or json.loads(docker(owner["docker_command"], "image", "inspect", options.image))[0]["Id"] != owner["image_id"]):
        raise RuntimeError("Recovery creation settings differ from the owned simulator source/image/group")
    records = []
    for index, worker in enumerate(owner["workers"]):
        info = json.loads(docker(owner["docker_command"], "inspect", worker["container_id"]))[0]
        labels = info["Config"].get("Labels") or {}
        directory = Path(worker["runtime_directory"]).resolve()
        mounts = info.get("Mounts", [])
        if (worker["env_id"] != index or info["Id"] != worker["container_id"]
                or labels.get(LABEL + ".runtime") != owner["runtime_id"]
                or labels.get(LABEL + ".env_id") != str(index)
                or info["HostConfig"]["NetworkMode"] != "none"
                or directory != root / f"env_{index:03d}"
                or cpu_set(options.cpus[index]) != set(worker["cpu_ids"])
                or cpu_set(info["HostConfig"]["CpusetCpus"]) != set(worker["cpu_ids"])
                or worker["ros_master_uri"].rstrip("/") != f"http://127.0.0.1:{options.master_port}"
                or not any(Path(item["Source"]).resolve() == directory and item["RW"] for item in mounts)
                or not any(Path(item["Source"]).resolve() == Path(owner["source_workspace"]).resolve()
                           and not item["RW"] for item in mounts)):
            raise RuntimeError("Simulator ownership, mounts, CPU assignment or ROS endpoint changed")
        command = info["Config"]["Cmd"]
        expected = {"--workspace": str(options.container_workspace), "--deploy-script": str(options.deploy_script),
                    "--robot-version": str(options.robot_version), "--task-id": str(options.task_id),
                    "--seed-offset": str(index * options.seed_stride)}
        if any(key not in command or command[command.index(key) + 1] != value for key, value in expected.items()):
            raise RuntimeError("Native task, robot, workspace or seed settings changed")
        records.append({"container_id": info["Id"], "name": info["Name"], "state": info["State"]})
    return arguments, owner, records


def rebuild_runtime(root, creation_file, num_envs, *, inference_env=None):
    """Replace only a verified owned group; retain its files and refresh namespaces."""
    root = Path(root).resolve(strict=True)
    arguments, owner, records = _checked_group(root, creation_file, num_envs, inference_env=inference_env)
    # Verify the entire group before stopping any member. Save launcher output
    # before removing its small writable layer; never remove images or volumes.
    stop_runtime(root, inference_env=inference_env)
    for worker in owner["workers"]:
        output = docker(owner["docker_command"], "logs", "--tail", "2000", worker["container_id"])
        (Path(worker["runtime_directory"]) / "container.log").write_text(output + "\n")
    (root / "retired_containers.json").write_text(json.dumps(records, indent=2) + "\n")
    for worker in owner["workers"]:
        docker(owner["docker_command"], "rm", worker["container_id"])
    retired = root.with_name(root.name + "_retired_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6])
    root.rename(retired)
    # The learner is taskset-bound to reserved CPUs. Only the standalone
    # creation process gets the original full affinity, not the learning thread.
    cpus = sorted(set(owner["learner_cpu_ids"]).union(*(set(w["cpu_ids"]) for w in owner["workers"])))
    entry = Path(__file__).resolve().parents[1] / "manage_post_training_simulators.py"
    subprocess.run(["taskset", "-c", ",".join(map(str, cpus)), sys.executable, "-B", "-u", str(entry),
                    *arguments], stdin=subprocess.DEVNULL, check=True)
    current = load_runtime(root / "runtime.json", num_envs, inference_env=inference_env)
    for worker in current["workers"]:
        inspect_worker(current, worker)
    return {"retired_runtime": str(retired), "runtime_id": current["runtime_id"]}


class RecoveryController:
    def __init__(self, runtime, creation_file, num_envs, *, inference_env=None, reuse_ready=False, max_recoveries=20,
                 max_stalled_recoveries=3, min_free_gib=10.0):
        require_simulation({"inference_env": inference_env}, "Automatic simulator recovery")
        self.inference_env = inference_env
        if type(reuse_ready) is not bool:
            raise ValueError("reuse_ready must be a boolean")
        self.reuse_ready = reuse_ready
        if (num_envs not in PARALLEL_ENV_COUNTS or type(max_recoveries) is not int or max_recoveries < 0
                or type(max_stalled_recoveries) is not int or max_stalled_recoveries < 1
                or not math.isfinite(min_free_gib) or min_free_gib < 0):
            raise ValueError("Invalid automatic recovery limits")
        self.runtime, self.creation_file = Path(runtime), Path(creation_file)
        self.num_envs, self.max_recoveries = num_envs, max_recoveries
        self.max_stalled, self.min_free_gib = max_stalled_recoveries, min_free_gib
        self.recoveries = self.stalled = 0
        self.last_failed_update = None
        self.managed = False

    def note_fault(self, error, checkpoint):
        if not isinstance(error, SimulationFault):
            raise TypeError("Only explicit simulation sim_faults may be retried")
        index = int(Path(checkpoint).name)
        self.stalled = self.stalled + 1 if index == self.last_failed_update else 1
        self.last_failed_update = index
        if self.recoveries >= self.max_recoveries or self.stalled >= self.max_stalled:
            raise RuntimeError("Automatic recovery limit reached; inspect the repeated simulator/policy failure") from error
        self.recoveries += 1
        return {"recovery_count": self.recoveries, "failures_at_checkpoint": self.stalled}

    def rebuild(self):
        if shutil.disk_usage(self.runtime.parent).free < self.min_free_gib * 1024**3:
            raise OSError("Insufficient free disk space for simulator recovery; cleanup is not automatic")
        # Mark ownership before rebuilding, so a partial creation is stopped on
        # CLI exit too. Creation/permission/identity failures are never retried.
        self.managed = True
        return rebuild_runtime(self.runtime, self.creation_file, self.num_envs, inference_env=self.inference_env)

    def prepare(self):
        if self.reuse_ready:
            if shutil.disk_usage(self.runtime.parent).free < self.min_free_gib * 1024**3:
                raise OSError("Insufficient free disk space for simulator training")
            _, owner, _ = _checked_group(self.runtime, self.creation_file, self.num_envs,
                                         inference_env=self.inference_env)
            runtime = load_runtime(self.runtime / "runtime.json", self.num_envs,
                                   inference_env=self.inference_env)
            if runtime != owner:
                raise RuntimeError("Ready runtime differs from its verified owner")
            for worker in runtime["workers"]:
                inspect_worker(runtime, worker)
            self.managed, self.reuse_ready = True, False
            return {"runtime_id": runtime["runtime_id"], "adopted_ready_runtime": True}
        return self.rebuild()

    def close(self):
        if self.managed and (self.runtime / "owner.json").is_file():
            stop_runtime(self.runtime, inference_env=self.inference_env)
        self.managed = False


def evaluate_after_training(runtime, source, config, experiment, *, inference_env=None, update_index=None):
    """Run the frozen suite or a committed checkpoint in an idle environment zero."""
    owner = checked_owner(Path(runtime).parent, inference_env=inference_env)
    runtime = load_runtime(runtime, len(owner["workers"]), inference_env=inference_env)
    worker = runtime["workers"][0]
    pid = inspect_worker(runtime, worker)
    directory = Path(experiment) / "evaluations"
    directory.mkdir(exist_ok=True)
    environment = worker_environment(directory)
    environment.update(ROS_MASTER_URI=worker["ros_master_uri"], ROS_IP="127.0.0.1")
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        environment["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    else:
        environment.pop("CUDA_VISIBLE_DEVICES", None)
    namespace = [*runtime["namespace_command"], "--target", str(pid), "--net",
                 "--setgid", str(os.getgid()), "--setuid", str(os.getuid()), "--", "env",
                 "-u", "PYTHONHOME", "-u", "ROS_HOSTNAME",
                 *[f"{key}={value}" for key, value in environment.items()]]
    probe = """import socket,sys,time,xmlrpc.client
socket.setdefaulttimeout(2)
master = xmlrpc.client.ServerProxy(sys.argv[1])
deadline = time.monotonic() + 180
while time.monotonic() < deadline:
    try:
        node = master.lookupNode('/post_training_probe', '/nodelet_manager')
        if node[0] == 1 and xmlrpc.client.ServerProxy(node[2]).getPid('/post_training_probe')[0] == 1:
            if all(master.lookupService('/post_training_probe', name)[0] == 1
                   for name in ('/simulator/reset', '/simulator/start', '/set_object_position')):
                break
    except (OSError, xmlrpc.client.Error):
        pass
    time.sleep(1)
else:
    raise TimeoutError('Native simulator not ready for frozen evaluation')
"""
    log = directory / ("suite_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6] + ".log")
    print("EVALUATION LOG:", log, flush=True)
    with log.open("wb") as stream:
        subprocess.run([*namespace, sys.executable, "-B", "-c", probe, worker["ros_master_uri"]],
                       stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=200)
        selected = ["--checkpoint-update", str(update_index)] if update_index is not None else []
        subprocess.run([*namespace, sys.executable, "-B", "-u", str(Path(source) / "kuavo_model/eval_post_training.py"),
                        "--source-repo", str(source), "--config", str(config),
                        "--inference-env", "sim",
                        "--checkpoint-manifest", str(Path(experiment) / "evaluation_checkpoints.json"), *selected],
                       cwd=directory, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return directory / ("summary.json" if update_index is None else f"summary_{update_index:06d}.json")
