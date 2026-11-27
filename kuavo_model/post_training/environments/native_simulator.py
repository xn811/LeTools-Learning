"""Standalone Python 3.8+ container entry; no model, training or ROS Python imports."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import pty
import runpy
import shlex
import signal
import subprocess
import threading
import time
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET
import xmlrpc.client


def overlay(lower, destination, runtime):
    upper, work = runtime / "upper", runtime / "work"
    for path in (upper, work, destination):
        path.mkdir(parents=True, exist_ok=True)
    if any(character in str(path) for path in (lower, upper, work) for character in ",:"):
        raise ValueError("Overlay paths cannot contain mount-option separators")
    subprocess.run(["mount", "-t", "overlay", "overlay", "-o",
                    "lowerdir=%s,upperdir=%s,workdir=%s" % (lower, upper, work), str(destination)], check=True)


def configure_native_launch(path, cpus, record_rosbag=False):
    """Configure only the private launch copy; MP4 capture is independent."""
    tree = ET.parse(path)
    assignments = tree.findall(".//rosparam[@param='isolated_cpus']")
    estimation = tree.findall(".//node[@name='ekf_se']")
    recorders = [(parent, child) for parent in tree.iter() for child in parent
                 if child.tag == "include" and Path(child.get("file", "")).name == "rosbag_nodelet.launch"]
    if len(cpus) < 3 or len(assignments) != 1 or len(estimation) != 1:
        raise ValueError("Expected one task controller CPU assignment and one estimator node")
    if len(recorders) != 1:
        raise ValueError("Expected exactly one native rosbag recorder include in the private task launch")
    assignments[0].text = json.dumps(cpus[:2])
    estimation[0].set("launch-prefix", "taskset -c %d" % cpus[2])
    if not record_rosbag:
        parent, recorder = recorders[0]
        parent.remove(recorder)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def rebase_model_path(value, workspace, package):
    path = Path(value)
    if not path.is_absolute() or workspace.resolve() in path.parents:
        return str(path)
    parts = path.parts
    marker = parts.index(package.name)
    candidate = package.joinpath(*parts[marker + 1:]).resolve()
    if package.resolve() not in candidate.parents:
        raise ValueError("Task model XML must stay inside its private package")
    return str(candidate)


def prepared_environment(workspace):
    # Reuse the verified image's native library environment without retaining
    # its ROS master/robot/GPU choices. Never import its Python SDK in the learner.
    names = ["PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "ROS_PACKAGE_PATH",
             "CMAKE_PREFIX_PATH", "PKG_CONFIG_PATH", "ROSLISP_PACKAGE_DIRECTORIES"]
    code = "import json,os; print('LETOOLS_ENV:' + json.dumps({k:os.environ[k] for k in %r if k in os.environ}))" % names
    command = "source %s; python3 -c %s" % (shlex.quote(str(workspace / "devel/setup.zsh")), shlex.quote(code))
    result = subprocess.check_output(["zsh", "-ic", command], text=True, timeout=30)
    records = [line[len("LETOOLS_ENV:"):] for line in result.splitlines() if line.startswith("LETOOLS_ENV:")]
    if len(records) != 1:
        raise RuntimeError("Cannot identify the configured native simulator environment")
    return json.loads(records[0])


class Transport(xmlrpc.client.Transport):
    def make_connection(self, host):
        connection = super().make_connection(host)
        connection.timeout = 2
        return connection


class NativeLaunch:
    def __init__(self, original, logs, task_script, seed_offset):
        self.original, self.logs = original, logs
        self.task_script, self.seed_offset = str(task_script), seed_offset
        self.round = 0
        self.children = []
        self.terminals = []

    def _close_finished_terminals(self, force=False):
        retained = []
        for child, descriptor in self.terminals:
            if force or child.poll() is not None:
                os.close(descriptor)
            else:
                retained.append((child, descriptor))
        self.terminals = retained

    def _launch_with_idle_terminal(self, command, args, kwargs):
        # Native keyboard readers use select()+getchar() without an EOF check.
        # A closed Docker stdin therefore produces endless invalid key events.
        # Keep a private terminal open, with no injected input, for each launch.
        self._close_finished_terminals()
        master, slave = pty.openpty()
        try:
            child = self.original(command, *args, **dict(kwargs, stdin=slave))
        except BaseException:
            os.close(master)
            raise
        finally:
            os.close(slave)
        self.terminals.append((child, master))
        return child

    def __call__(self, command, *args, **kwargs):
        # Upstream uses setsid in preexec_fn. The readiness watcher is a thread;
        # use Popen's native session option instead of Python after fork.
        if kwargs.get("preexec_fn") is os.setsid:
            kwargs.pop("preexec_fn")
            kwargs["start_new_session"] = True
        if isinstance(command, (list, tuple)):
            command = list(command)
            if command == ["roscore"]:
                command = ["sleep", "infinity"]
            elif len(command) > 1 and str(command[1]) == self.task_script and "--seed" in command:
                position = command.index("--seed") + 1
                command[position] = str(int(command[position]) + self.seed_offset)
            if command and Path(str(command[0])).name == "roslaunch":
                self.round += 1
                path = self.logs / ("round_%06d.log" % self.round)
                try:
                    self.logs.mkdir(parents=True, exist_ok=True)
                    stream = path.open("ab", buffering=0)
                except OSError as error:
                    print("[LeTools] launch log unavailable: %r; using container output" % error, flush=True)
                    kwargs.update(stdout=None, stderr=subprocess.STDOUT)
                    child = self._launch_with_idle_terminal(command, args, kwargs)
                else:
                    print("[LeTools] native launch log: %s" % path, flush=True)
                    try:
                        kwargs.update(stdout=stream, stderr=subprocess.STDOUT)
                        child = self._launch_with_idle_terminal(command, args, kwargs)
                    finally:
                        stream.close()
                self.children.append(child)
                return child
        child = self.original(command, *args, **kwargs)
        self.children.append(child)
        return child

    def close(self):
        for process in self.children:
            if process.poll() is None:
                try:
                    # Only upstream children explicitly launched into their own
                    # sessions have process groups owned by this entry.
                    if os.getpgid(process.pid) == process.pid:
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()
                except ProcessLookupError:
                    pass
        self._close_finished_terminals(force=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "lower", "runtime", "deploy-script"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--master-uri", required=True)
    parser.add_argument("--cpus", required=True)
    parser.add_argument("--robot-version", type=int, required=True)
    parser.add_argument("--runtime-id", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--seed-offset", type=int, required=True)
    parser.add_argument("--time-wait", type=float, required=True)
    parser.add_argument("--record-native-rosbag", action="store_true",
                        help="Enable additional native ROS bag recording; independent of rollout MP4 video")
    parser.add_argument("--robot-config-lower", type=Path)
    parser.add_argument("--robot-config-target", type=Path)
    args = parser.parse_args()
    uri = urlsplit(args.master_uri)
    if uri.scheme != "http" or uri.hostname != "127.0.0.1" or not uri.port:
        raise ValueError("Native worker requires a namespace-local ROS master")
    if not os.environ.get("DISPLAY"):
        raise RuntimeError("Hidden GLFW rendering still requires DISPLAY")
    cpus = [int(value) for value in args.cpus.split(",")]
    overlay(args.lower, args.workspace, args.runtime / "workspace")
    if args.robot_config_lower is not None:
        overlay(args.robot_config_lower, args.robot_config_target, args.runtime / "robot_config")
    source = (args.workspace / args.deploy_script).resolve(strict=True)
    if args.workspace.resolve() not in source.parents:
        raise ValueError("Native task launcher must be inside its private workspace")
    configure_native_launch(source.parents[2] / "launch" / ("load_kuavo_mujoco_sim%d.launch" % args.task_id),
                            cpus, args.record_native_rosbag)
    probe = ".letools_write_probe_" + args.runtime_id
    (args.workspace / probe).write_text(args.runtime_id)
    os.environ.update(prepared_environment(args.workspace))
    os.environ.update(ROS_MASTER_URI=args.master_uri, ROS_IP="127.0.0.1",
                      ROBOT_VERSION=str(args.robot_version), MUJOCO_HEADLESS="1", CUDA_VISIBLE_DEVICES="0",
                      ROS_HOME=str(args.runtime / "ros"), PYTHONDONTWRITEBYTECODE="1")
    os.environ.pop("ROS_HOSTNAME", None)
    subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
    subprocess.run(["ip", "link", "set", "lo", "multicast", "on"], check=True)
    subprocess.run(["ip", "route", "replace", "224.0.0.0/4", "dev", "lo"], check=True)
    original = subprocess.Popen
    master = original(["roscore", "-p", str(uri.port)], start_new_session=True)
    stop = threading.Event()

    def ready():
        while not stop.wait(0.5):
            try:
                server = xmlrpc.client.ServerProxy(args.master_uri, transport=Transport())
                if all(server.lookupService("/letools_runtime_probe", name)[0] == 1
                       for name in ("/simulator/reset", "/set_object_position")):
                    report = {"runtime_id": args.runtime_id, "private_overlay": True, "write_probe": probe,
                              "network_namespace_inode": os.stat("/proc/self/ns/net").st_ino,
                              "native_cpu_ids": sorted(os.sched_getaffinity(0)),
                              "seed_offset": args.seed_offset, "native_rosbag_recording": args.record_native_rosbag,
                              "ready_at": datetime.now().isoformat()}
                    temporary = args.runtime / "ready.pending.json"
                    temporary.write_text(json.dumps(report, indent=2) + "\n")
                    temporary.replace(args.runtime / "ready.json")
                    return
            except (OSError, xmlrpc.client.Error):
                continue

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, interrupt)
    adapter = NativeLaunch(original, args.runtime / "launch_logs", source.parent / ("eval%d.py" % args.task_id),
                           args.seed_offset)
    watcher = threading.Thread(target=ready, daemon=True)
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                response = xmlrpc.client.ServerProxy(args.master_uri, transport=Transport()).getPid("/letools_runtime_probe")
                if response[0] == 1:
                    break
            except (OSError, xmlrpc.client.Error):
                pass
            if master.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("Private ROS master failed to start")
            time.sleep(0.1)
        os.chdir(source.parent)
        namespace = runpy.run_path(str(source), run_name="letools_external_task")
        function = namespace["main"]
        globals_ = function.__globals__
        generate = globals_["generate_cfg"]
        globals_["generate_cfg"] = lambda seed: generate(seed + args.seed_offset)
        # Upstream task launchers may retain absolute model paths. Rebase only
        # their model XML arguments into this private package, without editing
        # the original source or embedding an installation path here.
        randomize = globals_["randomize_mjcf"]
        package = source.parents[2]

        def private_randomize(*values, **options):
            for key in ("in_path", "out_path"):
                options[key] = rebase_model_path(options[key], args.workspace, package)
            return randomize(*values, **options)

        globals_["randomize_mjcf"] = private_randomize
        subprocess.Popen = adapter
        watcher.start()
        function(True, args.task_id, args.time_wait)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        subprocess.Popen = original
        adapter.close()
        if master.poll() is None:
            os.killpg(master.pid, signal.SIGTERM)
        try:
            master.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(master.pid, signal.SIGKILL)
            master.wait(timeout=2)


if __name__ == "__main__":
    main()
