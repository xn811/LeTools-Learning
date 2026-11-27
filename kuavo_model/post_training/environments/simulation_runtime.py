"""Owned Docker runtimes: read-only source plus per-worker copy-on-write overlay."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

from .sim_parallel_pool import LABEL, cpu_set
from ..tasks.registry import require_simulation


def write_json(path, value):
    temporary = Path(path).with_suffix(".pending.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def docker(command, *args, timeout=30):
    return subprocess.check_output([*command, *args], text=True, stderr=subprocess.STDOUT, timeout=timeout).strip()


def source_fingerprint(package):
    """Record mutable native inputs; private overlays must not change them."""
    paths = [*Path(package).glob("models/**/*.xml"), *Path(package).glob("launch/*.launch")]
    if not paths:
        raise ValueError("Native task XML/launch inputs are missing")
    return {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths) if path.is_file()}


def inspect_runtime(root):
    owner = checked_owner(root)
    if source_fingerprint(Path(owner["source_package"])) != owner["source_fingerprint"]:
        raise RuntimeError("Original native XML/launch inputs changed; inspect source writers")
    for worker in owner["workers"]:
        from .sim_parallel_pool import inspect_worker
        inspect_worker(owner, worker)
    print(json.dumps(owner, indent=2))
    print("PASS: owned containers and unchanged original native XML/launch inputs")


def checked_owner(root):
    value = json.loads((Path(root) / "owner.json").read_text())
    require_simulation(value, "Owned simulator runtime")
    if value.get("format_version") != 1 or not value.get("runtime_id"):
        raise ValueError("Not an owned simulator runtime")
    return value


def stop_runtime(root):
    owner = checked_owner(root)
    for worker in owner["workers"]:
        information = json.loads(docker(owner["docker_command"], "inspect", worker["container_id"]))[0]
        labels = information["Config"].get("Labels") or {}
        if (information["Id"] != worker["container_id"]
                or labels.get(LABEL + ".runtime") != owner["runtime_id"]
                or labels.get(LABEL + ".env_id") != str(worker["env_id"])):
            raise RuntimeError("Container ownership changed; refusing to stop it")
    for worker in owner["workers"]:
        print(docker(owner["docker_command"], "stop", "-t", "20", worker["container_id"], timeout=30))
    print("STOPPED: owned simulator containers only; artifacts and images retained")


def create_runtime(args):
    if (not math.isfinite(args.time_wait) or args.time_wait <= 0
            or not math.isfinite(args.ready_timeout) or args.ready_timeout <= 0
            or args.seed_stride <= 0):
        raise ValueError("Runtime deadlines and seed stride must be positive and finite")
    selected = [cpu_set(value) for value in args.cpus]
    if len(selected) not in {2, 4} or any(len(value) < 3 for value in selected):
        raise ValueError("Supply two or four disjoint --cpus assignments, each with at least three CPUs")
    allowed = set(os.sched_getaffinity(0))
    used = set()
    for value in selected:
        if value & used or not value <= allowed:
            raise ValueError("Simulator CPU assignments overlap or include unavailable CPUs")
        used.update(value)
    learner = sorted(allowed - used)
    if not learner:
        raise ValueError("Reserve CPU capacity for the learner and ROS RPC workers")
    source = args.simulator_workspace.expanduser().resolve(strict=True)
    script = source / args.deploy_script
    if (not script.is_file() or not script.resolve().is_relative_to(source)
            or args.deploy_script.is_absolute() or not (script.parent / f"eval{args.task_id}.py").is_file()):
        raise ValueError("--deploy-script must name the existing task launcher relative to its workspace")
    target = args.container_workspace
    if not target.is_absolute() or any(character in str(target) for character in ",:"):
        raise ValueError("Container workspace must be absolute and have no mount-option separators")
    command = shlex.split(args.docker_command)
    namespace_command = shlex.split(args.namespace_command)
    if not command or not namespace_command or not args.display or not 0 < args.master_port < 65536:
        raise ValueError("Runtime commands, DISPLAY and master port must be supplied")
    root = args.runtime_root.expanduser().resolve()
    if root == source or root.is_relative_to(source):
        raise ValueError("Keep writable runtime artifacts outside the read-only simulator source workspace")
    for path in (source, root, args.x11_socket_directory, args.xauthority,
                 args.robot_config_directory, args.container_robot_config_directory):
        if path is not None and any(character in str(path) for character in ",:"):
            raise ValueError("Runtime mount paths cannot contain mount-option separators")
    if not args.x11_socket_directory.is_dir():
        raise ValueError("X11 socket directory does not exist")
    if args.xauthority is not None and not args.xauthority.is_file():
        raise ValueError("Xauthority file does not exist")
    if bool(args.robot_config_directory) != bool(args.container_robot_config_directory):
        raise ValueError("Supply both robot config source and container target, or neither")
    if args.robot_config_directory and not args.robot_config_directory.is_dir():
        raise ValueError("Robot configuration directory does not exist")
    if args.container_robot_config_directory and not args.container_robot_config_directory.is_absolute():
        raise ValueError("Container robot configuration target must be absolute")
    image = json.loads(docker(command, "image", "inspect", args.image))[0]["Id"]
    package = script.parent.parent.parent
    original_inputs = source_fingerprint(package)
    root.mkdir(parents=True, exist_ok=False)
    identity = uuid.uuid4().hex
    owner = {"format_version": 1, "inference_env": "sim", "runtime_id": identity, "docker_command": command,
             "namespace_command": namespace_command, "workers": [], "learner_cpu_ids": learner,
             "native_rosbag_recording": args.record_native_rosbag,
             "source_workspace": str(source), "image_id": image,
             "source_package": str(package), "source_fingerprint": original_inputs}
    write_json(root / "owner.json", owner)
    entry = Path(__file__).with_name("native_simulator.py")
    lower = target.parent / (".letools_lower_" + identity)
    runtime_mount = target.parent / (".letools_runtime_" + identity)
    container_entry = target.parent / (".letools_native_" + identity + ".py")
    try:
        for index, cpus in enumerate(selected):
            directory = root / f"env_{index:03d}"
            directory.mkdir()
            cpu_argument = ",".join(map(str, sorted(cpus)))
            uri = f"http://127.0.0.1:{args.master_port}"
            name = f"{args.name_prefix}_{identity[:8]}_{index}"
            mounts = ["--mount", f"type=bind,src={source},dst={lower},readonly",
                      "--mount", f"type=bind,src={directory},dst={runtime_mount}",
                      "--mount", f"type=bind,src={entry},dst={container_entry},readonly",
                      "--mount", f"type=bind,src={args.x11_socket_directory.resolve()},dst={args.x11_socket_directory},readonly"]
            environment = ["--env", f"DISPLAY={args.display}", "--env",
                           "NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display"]
            robot_arguments = []
            if args.robot_config_directory:
                robot_lower = target.parent / (".letools_robot_lower_" + identity)
                mounts += ["--mount", f"type=bind,src={args.robot_config_directory.resolve()},dst={robot_lower},readonly"]
                robot_arguments = ["--robot-config-lower", str(robot_lower),
                                   "--robot-config-target", str(args.container_robot_config_directory)]
            if args.xauthority is not None:
                auth = target.parent / (".letools_auth_" + identity)
                mounts += ["--mount", f"type=bind,src={args.xauthority.resolve()},dst={auth},readonly"]
                environment += ["--env", f"XAUTHORITY={auth}"]
            create = ["create", "--name", name, "--network", "none", "--cpuset-cpus", cpu_argument,
                      "--gpus", f"device={args.gpu}", "--cap-add", "SYS_ADMIN", "--cap-add", "NET_ADMIN",
                      "--cap-add", "SYS_NICE", "--security-opt", "apparmor=unconfined", "--ulimit", "rtprio=99",
                      "--label", f"{LABEL}.runtime={identity}", "--label", f"{LABEL}.env_id={index}",
                      *mounts, *environment, "--entrypoint", "python3", image, "-u", str(container_entry),
                      "--workspace", str(target), "--lower", str(lower), "--runtime", str(runtime_mount),
                      "--deploy-script", str(args.deploy_script), "--master-uri", uri,
                      "--cpus", cpu_argument, "--robot-version", str(args.robot_version),
                      "--task-id", str(args.task_id), "--seed-offset", str(index * args.seed_stride),
                      "--time-wait", str(args.time_wait), "--runtime-id", identity, *robot_arguments,
                      *(["--record-native-rosbag"] if args.record_native_rosbag else [])]
            container = docker(command, *create)
            worker = {"env_id": index, "container_id": container, "container_name": name,
                      "runtime_directory": str(directory), "source_workspace": str(source),
                      "cpu_ids": sorted(cpus), "ros_master_uri": uri, "seed_offset": index * args.seed_stride}
            owner["workers"].append(worker)
            write_json(root / "owner.json", owner)
            docker(command, "start", container)
        deadline = time.monotonic() + args.ready_timeout
        while time.monotonic() < deadline:
            all_ready = True
            for worker in owner["workers"]:
                ready = Path(worker["runtime_directory"]) / "ready.json"
                if not ready.is_file():
                    all_ready = False
                    info = json.loads(docker(command, "inspect", worker["container_id"]))[0]
                    if not info["State"]["Running"]:
                        raise RuntimeError(f"Simulator exited: {docker(command, 'logs', '--tail', '35', worker['container_id'])}")
                    continue
                report = json.loads(ready.read_text())
                if report["runtime_id"] != identity or not report["private_overlay"]:
                    raise RuntimeError("Simulator did not report its owned copy-on-write workspace")
                if report.get("native_rosbag_recording") is not args.record_native_rosbag:
                    raise RuntimeError("Native rosbag recording differs from the requested setting")
                if (source / report["write_probe"]).exists():
                    raise RuntimeError("Simulator wrote into the original source workspace")
                if set(report["native_cpu_ids"]) != set(worker["cpu_ids"]):
                    raise RuntimeError("Native simulator CPU assignment differs from its manifest")
                worker["network_namespace_inode"] = report["network_namespace_inode"]
            if all_ready:
                if source_fingerprint(package) != original_inputs:
                    raise RuntimeError("Original native XML/launch inputs changed during startup")
                owner["complete"] = True
                write_json(root / "owner.json", owner)
                write_json(root / "runtime.json", owner)
                print("RUNTIME:", root / "runtime.json")
                print("LEARNER_CPUS:", ",".join(map(str, learner)))
                return
            time.sleep(0.5)
        raise TimeoutError("Isolated simulators did not become ready before their deadline")
    except BaseException as error:
        write_json(root / "creation_failure.json", {"error": repr(error)})
        try:
            stop_runtime(root)
        except Exception as cleanup_error:
            write_json(root / "cleanup_failure.json", {"error": repr(cleanup_error)})
        raise


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("create")
    create.add_argument("--runtime-root", type=Path, required=True)
    create.add_argument("--image", required=True, help="Existing verified native simulator image; never downloaded automatically")
    create.add_argument("--simulator-workspace", type=Path, required=True)
    create.add_argument("--container-workspace", type=Path, required=True)
    create.add_argument("--deploy-script", type=Path, required=True)
    create.add_argument("--robot-version", type=int, required=True)
    create.add_argument("--master-port", type=int, required=True)
    create.add_argument("--cpus", action="append", required=True)
    create.add_argument("--gpu", required=True)
    create.add_argument("--display", required=True)
    create.add_argument("--x11-socket-directory", type=Path, required=True)
    create.add_argument("--xauthority", type=Path)
    create.add_argument("--robot-config-directory", type=Path)
    create.add_argument("--container-robot-config-directory", type=Path)
    create.add_argument("--docker-command", default="docker")
    create.add_argument("--namespace-command", default="sudo -n nsenter")
    create.add_argument("--name-prefix", default="letools_sim")
    create.add_argument("--task-id", type=int, default=1, choices=(1,))
    create.add_argument("--seed-stride", type=int, default=100000)
    create.add_argument("--time-wait", type=float, default=15.0)
    create.add_argument("--record-native-rosbag", action="store_true",
                        help="Enable extra native ROS bags; disabled by default and separate from rollout MP4 video")
    create.add_argument("--ready-timeout", type=float, default=180.0)
    for action in ("inspect", "stop"):
        commands.add_parser(action).add_argument("--runtime-root", type=Path, required=True)
    return parser


def main():
    args = argument_parser().parse_args()
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Simulator runtime management runs on Linux")
    if args.action == "create":
        create_runtime(args)
    elif args.action == "stop":
        stop_runtime(args.runtime_root)
    else:
        inspect_runtime(args.runtime_root)
