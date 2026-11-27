"""Simulation-only CPU ROS RPC worker inside an owned Docker net namespace."""

import os
import shutil
import subprocess
import sys
import traceback
from types import SimpleNamespace


def probe_ros_cli(timeout):
    """Expose interpreter/import failures before the SDK labels them absent nodes."""
    executable = shutil.which("rosnode")
    if executable is None:
        raise RuntimeError("ROS CLI preflight: rosnode is missing from the activated PATH")
    result = subprocess.run([executable, "list"], capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError("ROS CLI preflight failed before SDK initialization: "
                           + (result.stdout + result.stderr)[-12000:])
    return {"executable": executable, "nodes": [line.strip() for line in result.stdout.splitlines() if line.strip()]}


def main():
    # Keep SDK/native stdout out of the binary IPC stream, including C writes.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    from post_training.environments.worker_protocol import receive_packet, send_packet

    first = receive_packet(sys.stdin.buffer)
    payload = first["payload"]
    cfg, worker = payload["cfg"], payload["worker"]
    from post_training.tasks.registry import require_simulation
    require_simulation(cfg["environment"], "ROS simulation rollout worker")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["ROS_MASTER_URI"] = worker["ros_master_uri"]
    os.environ["ROS_IP"] = "127.0.0.1"
    os.environ.pop("ROS_HOSTNAME", None)
    from post_training.bootstrap import configure_source_repo
    configure_source_repo(cfg.get("source_repo"))
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from post_training.tasks.registry import resolve_task

    task = resolve_task(cfg["environment"]["inference_env"], cfg["environment"]["task_name"],
                        cfg["environment"]["task_config"])
    adapter = SimpleNamespace(spec=payload["spec"], feature_shapes=payload["feature_shapes"])
    environment = recorder = None
    video_metadata = {}
    last_result = None

    def finish_video(error=None):
        nonlocal recorder
        if recorder is None:
            return None
        environment.set_video_recorder(None)
        try:
            return recorder.close(**video_metadata, episode_failed=error is not None, episode_error=error,
                                  success=bool(last_result and last_result.info["success"]),
                                  stop_reason="invalid_episode" if error else
                                  (last_result.info["stop_reason"] if last_result else "not_started"))
        finally:
            recorder = None

    try:
        deployment = task.load_and_validate_deployment(cfg, adapter.spec)
        cli = probe_ros_cli(cfg["environment"]["operation_timeout_seconds"])
        environment = task.create_environment(cfg, adapter, deployment)
        send_packet(output, {"ok": True, "command": "initialize", "value": {
            "env_id": worker["env_id"], "uid": os.getuid(), "pid": os.getpid(),
            "network_namespace_inode": os.stat("/proc/self/ns/net").st_ino,
            "ros_master_uri": os.environ["ROS_MASTER_URI"],
            "cpu_ids": sorted(os.sched_getaffinity(0)), "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "python_executable": sys.executable, "rosnode_cli": cli,
            "working_directory": os.getcwd(), "ros_home": os.environ["ROS_HOME"],
        }})
        while True:
            request = receive_packet(sys.stdin.buffer)
            command, value = request["command"], request.get("payload")
            if command == "reset":
                if recorder is not None:
                    raise RuntimeError("Previous worker episode has not been finalized")
                last_result = None
                if value.get("video_directory"):
                    from post_training.common.rollout_video import EpisodeVideoRecorder
                    recorder = EpisodeVideoRecorder(value["video_directory"], adapter.spec.image_keys,
                                                      adapter.spec.control_hz)
                    environment.set_video_recorder(recorder)
                    video_metadata = value["video_metadata"]
                result = environment.reset(seed=value.get("seed"))
            elif command == "step":
                result = last_result = environment.step(value)
            elif command == "finish":
                try:
                    environment.finish_episode()
                except BaseException as error:
                    finish_video(repr(error))
                    raise
                result = finish_video()
            elif command == "close":
                finish_video("worker closed")
                environment.close()
                environment = None
                send_packet(output, {"ok": True, "command": command, "value": None})
                return
            else:
                raise ValueError(f"Unknown worker operation: {command}")
            send_packet(output, {"ok": True, "command": command, "value": result})
    except BaseException as error:
        traceback.print_exc()
        try:
            finish_video(repr(error))
        except Exception:
            traceback.print_exc()
        from post_training.environments.sim_faults import SimulationFault
        send_packet(output, {"ok": False, "error": repr(error),
                             "simulation_fault": error.code if isinstance(error, SimulationFault) else None})
    finally:
        if environment is not None:
            try:
                environment.close()
            except BaseException:
                traceback.print_exc()
        output.close()


if __name__ == "__main__":
    main()
