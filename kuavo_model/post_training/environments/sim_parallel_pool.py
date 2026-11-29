"""Simulation-only ROS worker pool joining owned Docker network namespaces."""

import json
import logging
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit

from .worker_protocol import receive_packet, send_packet
from .sim_faults import RECOVERABLE_CODES, SimulationFault
from ..tasks.registry import require_simulation
from ..common.parallel import PARALLEL_ENV_COUNTS


LABEL = "org.letools.post_training"


def worker_environment(directory, inherited=None):
    """Keep activation paths, never export this interpreter's sys.path to CLIs.

    ROS executables may use a different Python minor version in their shebang.
    In particular, forwarding the learner's stdlib would break those children.
    The worker bootstraps additional source imports inside its own interpreter.
    """
    inherited = os.environ if inherited is None else inherited
    names = ("PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "HOME", "USER", "LOGNAME", "SHELL",
             "ROS_DISTRO", "ROS_ROOT", "ROS_ETC_DIR", "ROS_PACKAGE_PATH", "ROS_PYTHON_VERSION",
             "ROSLISP_PACKAGE_DIRECTORIES", "CMAKE_PREFIX_PATH", "ROBOT_VERSION")
    environment = {key: inherited[key] for key in names if key in inherited}
    paths = [str(Path(__file__).resolve().parents[2]), *environment.get("PYTHONPATH", "").split(os.pathsep)]
    environment.update(
        PYTHONPATH=os.pathsep.join(dict.fromkeys(path for path in paths if path)),
        ROS_HOME=str(Path(directory) / "ros"), ROS_LOG_DIR=str(Path(directory) / "ros/log"),
        CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )
    return environment


def start_rpc_worker(command, log, directory=None):
    # Keep the caller's controlling terminal/session for sudo's tty-scoped
    # credentials, while retaining a separate group for bounded cleanup.
    # The learner uses Python >=3.11; only the native container entry uses 3.8.
    return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=log, process_group=0, cwd=directory)


def cpu_set(value):
    result = set()
    for part in value.split(","):
        ends = part.split("-")
        if len(ends) == 1:
            result.add(int(ends[0]))
        elif len(ends) == 2 and int(ends[0]) <= int(ends[1]):
            result.update(range(int(ends[0]), int(ends[1]) + 1))
        else:
            raise ValueError("Invalid CPU set")
    if not result or min(result) < 0:
        raise ValueError("CPU set must be nonempty and nonnegative")
    return result


def runtime_for_mode(value, inference_env=None, *, context):
    """Read legacy manifests only when the caller explicitly selected sim.

    This returns a new mapping and never rewrites the operator's JSON. An
    existing mode cannot be overridden, including null/unknown/real values.
    General task/config mode resolution still defaults to real.
    """
    if not isinstance(value, dict):
        raise ValueError("Runtime manifest must be a mapping")
    if inference_env is not None:
        require_simulation({"inference_env": inference_env}, context)
        if "inference_env" not in value:
            value = {**value, "inference_env": inference_env}
    require_simulation(value, context)
    return value


def load_runtime(path, num_envs, *, inference_env=None):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    value = runtime_for_mode(value, inference_env, context="Parallel simulator runtime manifest")
    workers = value.get("workers", [])
    if (value.get("format_version") != 1 or value.get("complete") is not True
            or len(workers) != num_envs or num_envs not in PARALLEL_ENV_COUNTS):
        raise ValueError("Parallel runtime must describe exactly two or four workers")
    for key in ("docker_command", "namespace_command"):
        if not isinstance(value.get(key), list) or not value[key] or any(
                not isinstance(item, str) or not item for item in value[key]):
            raise ValueError(f"Invalid parallel runtime {key}")
    if not value.get("runtime_id"):
        raise ValueError("Parallel runtime identity is missing")
    namespaces, directories, cpus, containers = set(), [], set(), set()
    for index, worker in enumerate(workers):
        if worker["env_id"] != index or worker["container_id"] in containers:
            raise ValueError("Worker indices/containers must be unique")
        containers.add(worker["container_id"])
        namespace = worker["network_namespace_inode"]
        if type(namespace) is not int or namespace <= 0 or namespace in namespaces:
            raise ValueError("Every simulator needs a distinct network namespace")
        namespaces.add(namespace)
        directory = Path(worker["runtime_directory"]).resolve(strict=True)
        if any(directory == old or directory in old.parents or old in directory.parents for old in directories):
            raise ValueError("Simulator write directories overlap")
        directories.append(directory)
        selected = set(worker["cpu_ids"])
        if not selected or any(type(cpu) is not int or cpu < 0 for cpu in selected) or selected & cpus:
            raise ValueError("Native simulator CPU assignments overlap or are invalid")
        cpus.update(selected)
        uri = urlsplit(worker["ros_master_uri"])
        if uri.scheme != "http" or uri.hostname != "127.0.0.1" or not uri.port:
            raise ValueError("Isolated workers must address their namespace-local ROS master")
    return value


def inspect_worker(runtime, worker):
    info = json.loads(subprocess.check_output(
        [*runtime["docker_command"], "inspect", worker["container_id"]], text=True, timeout=15,
    ))[0]
    labels = info["Config"].get("Labels") or {}
    if (info["Id"] != worker["container_id"] or not info["State"]["Running"]
            or info["HostConfig"]["NetworkMode"] != "none"
            or labels.get(LABEL + ".runtime") != runtime["runtime_id"]
            or labels.get(LABEL + ".env_id") != str(worker["env_id"])
            or cpu_set(info["HostConfig"]["CpusetCpus"]) != set(worker["cpu_ids"])):
        raise RuntimeError("Simulator identity, network isolation or CPU assignment changed")
    mounts = info.get("Mounts", [])
    lower = Path(worker["source_workspace"]).resolve()
    writes = Path(worker["runtime_directory"]).resolve()
    if not any(Path(item["Source"]).resolve() == lower and not item["RW"] for item in mounts):
        raise RuntimeError("Simulator source workspace must be mounted read-only")
    if not any(Path(item["Source"]).resolve() == writes and item["RW"] for item in mounts):
        raise RuntimeError("Simulator private write directory is missing")
    return int(info["State"]["Pid"])


def worker_session_directory(run_dir):
    """Keep the first worker layout; reopened pools retain all earlier evidence."""
    directory = Path(run_dir) / "workers"
    try:
        directory.mkdir()
    except FileExistsError:
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Existing workers path must be a real directory") from None
        directory = Path(tempfile.mkdtemp(prefix="session_", dir=directory))
    return directory


class ParallelEnvironmentPool:
    def __init__(self, cfg, spec, feature_shapes, run_dir):
        require_simulation(cfg["environment"], "ParallelEnvironmentPool")
        self.num_envs = cfg["environment"]["num_envs"]
        self.runtime = load_runtime(cfg["parallel"]["runtime_manifest"], self.num_envs,
                                    inference_env=cfg["environment"]["inference_env"])
        native_cpus = {cpu for worker in self.runtime["workers"] for cpu in worker["cpu_ids"]}
        if native_cpus & set(os.sched_getaffinity(0)):
            raise RuntimeError("Launch the learner with taskset on the runtime's learner_cpu_ids")
        self.timeout = cfg["parallel"]["worker_timeout_seconds"]
        self.shutdown_timeout = min(self.timeout, 2 * cfg["environment"]["operation_timeout_seconds"] + 25)
        self.messages = queue.Queue()
        self.processes, self.logs, self.threads, self.pending = {}, {}, {}, {}
        self.identities = []
        self.closed = False
        directory = worker_session_directory(run_dir)
        worker_script = Path(__file__).with_name("sim_rollout_worker.py")
        try:
            inspected = [(worker, inspect_worker(self.runtime, worker)) for worker in self.runtime["workers"]]
            for worker, pid in inspected:
                index = worker["env_id"]
                log = (directory / f"env_{index:03d}.log").open("wb")
                self.logs[index] = log
                worker_directory = directory / f"env_{index:03d}"
                worker_directory.mkdir()
                # sudo may clear activation variables. Restore only the
                # explicit runtime environment after dropping to caller UID.
                environment = worker_environment(worker_directory)
                command = [*self.runtime["namespace_command"], "--target", str(pid), "--net",
                           "--setgid", str(os.getgid()), "--setuid", str(os.getuid()), "--",
                           "env", "-u", "PYTHONHOME", *[f"{key}={value}" for key, value in environment.items()],
                           sys.executable, "-B", "-u", str(worker_script)]
                process = start_rpc_worker(command, log, worker_directory)
                self.processes[index] = process
                self.pending[index] = ("initialize", time.monotonic() + self.timeout)
                thread = threading.Thread(target=self._read, args=(index, process.stdout), daemon=True)
                self.threads[index] = thread
                thread.start()
                send_packet(process.stdin, {"command": "initialize", "payload": {
                    "cfg": cfg, "spec": spec, "feature_shapes": feature_shapes, "worker": worker,
                }})
            while self.pending:
                index, command, identity = self.receive()
                worker = self.runtime["workers"][index]
                if (command != "initialize" or identity["network_namespace_inode"] != worker["network_namespace_inode"]
                        or identity["uid"] != os.getuid()
                        or identity["cuda_visible_devices"] != ""
                        or native_cpus & set(identity["cpu_ids"])
                        or identity["network_namespace_inode"] == os.stat("/proc/self/ns/net").st_ino):
                    raise RuntimeError("ROS worker did not enter its owned isolated network namespace")
                self.identities.append(identity)
        except BaseException:
            try:
                self.close()
            except Exception:
                logging.getLogger("post_training").exception("Parallel worker cleanup failed")
            raise

    def _read(self, index, stream):
        try:
            while True:
                self.messages.put((index, receive_packet(stream)))
        except Exception as error:
            self.messages.put((index, {"ok": False, "error": repr(error)}))

    def submit(self, index, command, payload=None):
        if index in self.pending or self.closed:
            raise RuntimeError("Worker already has an operation in flight or pool is closed")
        self.pending[index] = (command, time.monotonic() + self.timeout)
        send_packet(self.processes[index].stdin, {"command": command, "payload": payload})

    def receive(self):
        while self.pending:
            if any(time.monotonic() >= deadline for _, deadline in self.pending.values()):
                raise TimeoutError("Parallel ROS worker exceeded its operation deadline; discard this rollout")
            try:
                index, message = self.messages.get(timeout=0.05)
            except queue.Empty:
                continue
            if index not in self.pending or not message.get("ok"):
                log = getattr(self, "logs", {}).get(index)
                operation = self.pending.get(index, ("unknown", 0))[0]
                location = f"; worker log: {log.name}" if log is not None else ""
                description = (f"Invalid episode in worker {index} during {operation}: "
                               f"{message.get('error', 'unexpected reply')}{location}")
                code = message.get("simulation_fault")
                if index in self.pending and isinstance(code, str) and code in RECOVERABLE_CODES:
                    raise SimulationFault(description, message["simulation_fault"], env_id=index, operation=operation)
                raise RuntimeError(description)
            command, _ = self.pending.pop(index)
            if message.get("command") != command:
                raise RuntimeError("Parallel worker response does not match the pending operation")
            return index, command, message["value"]
        raise RuntimeError("No parallel worker operation is pending")

    def close(self):
        if self.closed:
            return
        for index in self.processes:
            if self.processes[index].poll() is None:
                try:
                    # Queue close behind any current operation, so healthy
                    # workers can finalize their observed video prefix too.
                    send_packet(self.processes[index].stdin, {"command": "close", "payload": None})
                except (OSError, ValueError):
                    pass
        self.closed = True
        deadline = time.monotonic() + self.shutdown_timeout
        for process in self.processes.values():
            try:
                process.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                # This group contains only this pool's namespace RPC process
                # and its video encoders, never a native simulator or master.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    logging.getLogger("post_training").warning("Could not signal owned worker group %s", process.pid)
        for process in self.processes.values():
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    logging.getLogger("post_training").warning("Could not kill owned worker group %s", process.pid)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    logging.getLogger("post_training").warning("Owned worker %s has not exited", process.pid)
        for thread in self.threads.values():
            thread.join(1)
        for index, process in self.processes.items():
            # Do not close a buffered stream while a surviving read thread
            # holds its lock; that would defeat the cleanup deadline.
            if not self.threads[index].is_alive():
                for stream in (process.stdin, process.stdout):
                    stream.close()
        for log in self.logs.values():
            log.close()
