"""Verify private cv_bridge in isolated subprocesses, including native crashes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import traceback


def deployment_profile(simulation=False):
    """Dependency/import profile only; no robot or simulator is constructed."""
    if type(simulation) is not bool:
        raise ValueError("simulation must be an explicit boolean")
    return {"inference_env": "sim" if simulation else "real",
            "sdk": "1.2.2" if simulation else "1.3.3",
            "environment_class": "KuavoSimEnv" if simulation else "KuavoRealEnv"}


def native_environment_class(simulation=False):
    profile = deployment_profile(simulation)
    name = profile["environment_class"]
    module = importlib.import_module("kuavo_deploy.kuavo_env." + name)
    return getattr(module, name)


def write_json(path, value):
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def linked_paths(output):
    """Resolve loader paths, including $ORIGIN expansions containing '..'."""
    result = {}
    for line in output.splitlines():
        matched = re.match(r"\s*(\S+)\s+=>\s+(.+?)\s+\(0x[0-9a-fA-F]+\)\s*$", line)
        if matched and Path(matched[2]).is_absolute():
            result[matched[1]] = Path(matched[2]).resolve(strict=True)
    return result


def check_linkage(prefix):
    prefix = prefix.resolve(strict=True)
    bindings = sorted((prefix / "lib/python3.12/site-packages/cv_bridge/boost").glob("cv_bridge_boost*.so"))
    if len(bindings) != 1:
        raise RuntimeError(f"Expected one private cv_bridge extension: {bindings}")
    tf2_bindings = sorted((prefix / "lib/python3.12/site-packages/tf2_py").glob("_tf2*.so"))
    if len(tf2_bindings) != 1:
        raise RuntimeError(f"Expected one private tf2_py extension: {tf2_bindings}")
    roslz4_bindings = sorted((prefix / "lib/python3.12/site-packages/roslz4").glob("_roslz4*.so"))
    if len(roslz4_bindings) != 1:
        raise RuntimeError(f"Expected one private roslz4 extension: {roslz4_bindings}")
    cpp_library = prefix / "lib/libletools_cv_bridge.so"
    lz4_core = prefix / "lib/libletools_roslz4.so"
    if not lz4_core.is_file():
        raise RuntimeError(f"Missing private ROS LZ4 C library: {lz4_core}")
    libraries = [bindings[0], cpp_library, tf2_bindings[0], roslz4_bindings[0], lz4_core]
    results = {}
    for library in libraries:
        result = subprocess.run(["ldd", str(library)], capture_output=True, text=True, check=True)
        output = result.stdout + result.stderr
        if "not found" in output:
            raise RuntimeError(f"Unresolved dependencies for {library}:\n{output}")
        python_versions = re.findall(r"libpython(\d+\.\d+)", output)
        boost_versions = re.findall(r"libboost_python(\d+)", output)
        if any(found != "3.12" for found in python_versions):
            raise RuntimeError(f"Extension links another Python ABI:\n{output}")
        if any(found != "312" for found in boost_versions):
            raise RuntimeError(f"Extension links another Boost.Python ABI:\n{output}")
        if library == bindings[0]:
            resolved = linked_paths(output)
            private_boost = (prefix.parent / "boost/lib").resolve(strict=True)
            boost_paths = [path for name, path in resolved.items() if name.startswith("libboost_python")]
            if not boost_paths or any(not path.is_relative_to(private_boost) for path in boost_paths):
                raise RuntimeError(f"Extension is not using its private Boost.Python:\n{output}")
            expected_cpp = (prefix / "lib/libletools_cv_bridge.so").resolve(strict=True)
            if resolved.get("libletools_cv_bridge.so") != expected_cpp:
                raise RuntimeError(f"Extension is not using its private cv_bridge C++ library:\n{output}")
        elif library == roslz4_bindings[0]:
            resolved = linked_paths(output)
            if resolved.get("libletools_roslz4.so") != lz4_core.resolve(strict=True):
                raise RuntimeError(f"Extension is not using its private ROS LZ4 C library:\n{output}")
        elif library in (cpp_library, lz4_core):
            # Non-Python libraries must resolve all symbols. CPython symbols in
            # Python extensions themselves are supplied by the interpreter.
            relocated = subprocess.run(["ldd", "-r", str(library)], capture_output=True,
                                       text=True, check=True)
            relocation_output = relocated.stdout + relocated.stderr
            if "undefined symbol:" in relocation_output or "not found" in relocation_output:
                raise RuntimeError(f"Unresolved native relocations for {library}:\n{relocation_output}")
            output += "\nRelocation check:\n" + relocation_output
        results[str(library)] = output
    print("PASS: extension linkage uses the private libraries and Python 3.12 ABI", flush=True)
    return results


def check_bridge(prefix):
    import cv2
    import cv_bridge
    import numpy as np
    from cv_bridge import CvBridge

    module_path = Path(cv_bridge.__file__).resolve()
    if not module_path.is_relative_to(prefix.resolve()):
        raise RuntimeError(f"cv_bridge resolved outside the private prefix: {module_path}")
    bridge = CvBridge()
    image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    message = bridge.cv2_to_imgmsg(image, encoding="bgr8")
    restored = bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
    if not np.array_equal(image, restored):
        raise RuntimeError("BGR image roundtrip mismatch")
    rgb = bridge.imgmsg_to_cv2(message, desired_encoding="rgb8")
    if not np.array_equal(image[:, :, ::-1], rgb):
        raise RuntimeError("BGR/RGB color conversion mismatch")
    compressed = bridge.cv2_to_compressed_imgmsg(image, dst_format="png")
    uncompressed = bridge.compressed_imgmsg_to_cv2(compressed, desired_encoding="bgr8")
    if not np.array_equal(image, uncompressed):
        raise RuntimeError("Compressed image roundtrip mismatch")
    depth = np.arange(20, dtype=np.uint16).reshape(4, 5)
    big_endian = depth.astype(">u2")
    depth_message = bridge.cv2_to_imgmsg(big_endian, encoding="mono16")
    depth_restored = bridge.imgmsg_to_cv2(depth_message, desired_encoding="passthrough")
    if not np.array_equal(depth, depth_restored) or not depth_restored.dtype.isnative:
        raise RuntimeError("Big-endian NumPy 2 image conversion mismatch")
    print(f"PASS: CvBridge image/color/compressed/endian conversions: {module_path}", flush=True)
    return {"cv_bridge_path": str(module_path), "opencv_python": cv2.__version__,
            "numpy": np.__version__}


def check_tf2(prefix):
    import rospy
    import tf2_py
    from tf2_py import _tf2
    from geometry_msgs.msg import TransformStamped

    for module in (tf2_py, _tf2):
        if not Path(module.__file__).resolve().is_relative_to(prefix.resolve()):
            raise RuntimeError(f"tf2_py resolved outside the private prefix: {module.__file__}")
    buffer = tf2_py.BufferCore(rospy.Duration(10.0))
    transform = TransformStamped()
    transform.header.frame_id = "post_training_parent"
    transform.child_frame_id = "post_training_child"
    transform.header.stamp = rospy.Time(1, 0)
    transform.transform.translation.x = 1.25
    transform.transform.translation.y = -0.5
    transform.transform.translation.z = 0.75
    transform.transform.rotation.w = 1.0
    buffer.set_transform(transform, "post_training_environment_verifier")
    result = buffer.lookup_transform_core("post_training_parent", "post_training_child", rospy.Time(1, 0))
    actual = (result.transform.translation.x, result.transform.translation.y, result.transform.translation.z)
    if any(abs(value - expected) > 1e-9 for value, expected in zip(actual, (1.25, -0.5, 0.75))):
        raise RuntimeError(f"tf2 BufferCore transform mismatch: {actual}")
    try:
        buffer.lookup_transform_core("post_training_missing", "post_training_child", rospy.Time(1, 0))
    except tf2_py.LookupException:
        pass
    else:
        raise RuntimeError("tf2 did not raise LookupException for an unknown frame")
    print(f"PASS: private tf2_py BufferCore transform/exception checks: {_tf2.__file__}", flush=True)
    return {"tf2_py_path": str(Path(_tf2.__file__).resolve())}


def check_roslz4(prefix):
    import rospy
    import roslz4
    from roslz4 import _roslz4

    for module in (roslz4, _roslz4):
        if not Path(module.__file__).resolve().is_relative_to(prefix.resolve()):
            raise RuntimeError(f"roslz4 resolved outside the private prefix: {module.__file__}")
    payload = bytes(range(256)) * 2048
    compressor = _roslz4.LZ4Compressor()
    compressed = compressor.compress(payload[:12345]) + compressor.compress(payload[12345:]) + compressor.flush()
    if _roslz4.LZ4Decompressor().decompress(compressed) != payload:
        raise RuntimeError("Native ROS LZ4 compression roundtrip mismatch")
    print(f"PASS: private roslz4 streaming compression: {_roslz4.__file__}", flush=True)

    import rosbag
    from std_msgs.msg import String

    # Verify the original rosbag consumer with a tiny synthetic file, outside Git.
    with tempfile.TemporaryDirectory(prefix=".rosbag_lz4_check_", dir=prefix.parent) as directory:
        path = str(Path(directory) / "compatibility.bag")
        expected = [("/post_training_environment_check", f"record_{index}", float(index + 1))
                    for index in range(3)]
        with rosbag.Bag(path, "w", compression=rosbag.Compression.LZ4) as bag:
            for topic, data, timestamp in expected:
                bag.write(topic, String(data=data), t=rospy.Time.from_sec(timestamp))
        with rosbag.Bag(path, "r") as bag:
            actual = [(topic, message.data, timestamp.to_sec())
                      for topic, message, timestamp in bag.read_messages()]
        if actual != expected:
            raise RuntimeError(f"LZ4 rosbag read/write mismatch: {actual}")
    print("PASS: original rosbag LZ4 file roundtrip", flush=True)
    return {"roslz4_path": str(Path(_roslz4.__file__).resolve())}


def check_torch():
    import torch
    import torchvision

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the target environment")
    value = torch.randn(32, 32, device="cuda:0", requires_grad=True)
    loss = (value @ value.T).square().mean()
    loss.backward()
    torch.cuda.synchronize()
    if not torch.isfinite(loss).item() or not torch.isfinite(value.grad).all().item():
        raise RuntimeError("CUDA forward/backward produced non-finite values")
    print("PASS: CUDA forward/backward and torchvision import", flush=True)
    return {"torch": torch.__version__, "torchvision": torchvision.__version__,
            "torch_cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}


def runtime_abi_libraries(maps):
    """Classify actual mapped library basenames, not incidental directory text."""
    records = {}
    for line in maps.splitlines():
        columns = line.split(maxsplit=5)
        if len(columns) != 6:
            continue
        path = columns[5].removesuffix(" (deleted)")
        name = Path(path).name
        for family, pattern, expected in (
            ("python", r"libpython(\d+\.\d+)[a-z]*\.so(?:\..*)?", "3.12"),
            ("boost_python", r"libboost_python(\d+)\.so(?:\..*)?", "312"),
        ):
            matched = re.fullmatch(pattern, name)
            if matched:
                records[path] = {"family": family, "abi": matched[1], "path": path,
                                 "compatible": matched[1] == expected}
    return [records[path] for path in sorted(records)]


def check_process_abi(stage):
    libraries = runtime_abi_libraries(Path("/proc/self/maps").read_text(encoding="utf-8"))
    unexpected = [record for record in libraries if not record["compatible"]]
    if unexpected:
        extensions = {}
        for name, module in tuple(sys.modules.items()):
            file = getattr(module, "__file__", None)
            if not file or not str(file).endswith(".so"):
                continue
            if not (name.startswith(("tf", "ros", "PyKDL", "cv_bridge", "kuavo"))
                    or "/dist-packages/" in str(file)):
                continue
            try:
                result = subprocess.run(["ldd", str(file)], capture_output=True, text=True, timeout=10)
                dependency_lines = [line.strip() for line in (result.stdout + result.stderr).splitlines()
                                    if any(token in line for token in ("libpython", "libboost_python", "not found"))]
                extensions[name] = {"path": str(file), "python_links": dependency_lines,
                                    "ldd_returncode": result.returncode}
            except (OSError, subprocess.TimeoutExpired) as error:
                extensions[name] = {"path": str(file), "diagnostic_error": repr(error)}
        print("ABI_DIAGNOSTICS=" + json.dumps({"stage": stage, "libraries": libraries,
                                                "ros_native_extensions": extensions}, indent=2), flush=True)
        raise RuntimeError(f"Unexpected native Python ABI after {stage}: " + json.dumps(unexpected))
    print(f"PASS: process ABI after {stage}", flush=True)
    return libraries


def worker(args):
    profile = deployment_profile(args.simulation)
    sdk_version = version("kuavo_humanoid_sdk")
    if sdk_version != profile["sdk"]:
        raise RuntimeError(f"{profile['inference_env']} dependency verification requires SDK "
                           f"{profile['sdk']}, found {sdk_version}; use --simulation only for simulation")
    import rospy

    if rospy.core.is_initialized():
        raise RuntimeError("The environment verifier must not initialize a ROS node")
    check_process_abi("rospy import")
    if args.worker == "torch-first":
        torch_info = check_torch()
        bridge_info = check_bridge(args.prefix)
    else:
        bridge_info = check_bridge(args.prefix)
        torch_info = check_torch()
    check_process_abi("GPU and CvBridge checks")
    tf2_info = check_tf2(args.prefix)
    check_process_abi("private tf2_py checks")
    roslz4_info = check_roslz4(args.prefix)
    check_process_abi("private roslz4 and rosbag checks")
    # Exactly the native deployment imports, without constructing SDK objects.
    from kuavo_humanoid_sdk import KuavoSDK, KuavoRobot, KuavoRobotState, DexterousHand
    check_process_abi("kuavo_humanoid_sdk import")
    from kuavo_humanoid_sdk.msg.kuavo_msgs.msg import sensorsData, lejuClawState, lejuClawCommand
    from kuavo_humanoid_sdk.msg.kuavo_msgs.srv import changeArmCtrlMode, changeArmCtrlModeRequest
    from sensor_msgs.msg import CompressedImage, JointState
    from std_msgs.msg import Bool
    from std_srvs.srv import Trigger, SetBool
    check_process_abi("SDK and ROS message imports")
    NativeEnvironment = native_environment_class(args.simulation)
    check_process_abi(f"native {profile['environment_class']} import")
    from kuavo_deploy.utils.policy_loader import load_native_policy_bundle
    check_process_abi("native policy loader import")
    from lerobot.policies.factory import get_policy_class

    # Keep the full native API import checks explicit and visible to static tools.
    imported = (KuavoSDK, KuavoRobot, KuavoRobotState, DexterousHand, sensorsData,
                lejuClawState, lejuClawCommand, changeArmCtrlMode, changeArmCtrlModeRequest,
                CompressedImage, JointState, Bool, Trigger, SetBool, NativeEnvironment,
                load_native_policy_bundle)
    if any(item is None for item in imported):
        raise RuntimeError("A required deployment API is absent")
    print(f"PASS: ROS / SDK {sdk_version} / native {profile['inference_env']} environment imports only", flush=True)
    for kind in ("diffusion",):
        policy_class = get_policy_class(kind)
        print(f"PASS: native {kind}: {policy_class.__module__}.{policy_class.__name__}", flush=True)
        check_process_abi(f"native {kind} policy import")
    for module in ("post_training.policies.diffusion.adapter",
                   "post_training.algorithms.ppo.trainer"):
        importlib.import_module(module)
        print(f"PASS: {module}", flush=True)
        check_process_abi(module)
    if rospy.core.is_initialized():
        raise RuntimeError("Import checks unexpectedly initialized ROS")
    native_abi = check_process_abi("all imports")
    print("WORKER_RESULT=" + json.dumps({"order": args.worker, "sdk": sdk_version,
                                         "inference_env": profile["inference_env"],
                                         "native_environment": profile["environment_class"],
                                         "native_abi": native_abi, **torch_info, **bridge_info,
                                         **tf2_info, **roslz4_info}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--simulation", action="store_true",
                        help="Explicit simulation profile: SDK 1.2.2 / KuavoSimEnv; default is SDK 1.3.3 / KuavoRealEnv")
    parser.add_argument("--worker", choices=("torch-first", "bridge-first"))
    args = parser.parse_args()
    args.prefix = args.prefix.resolve()
    args.source_repo = args.source_repo.resolve()
    if args.worker:
        worker(args)
        return
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {"format_version": 1, "status": "running", "simulation": args.simulation,
              "inference_env": deployment_profile(args.simulation)["inference_env"],
              "scope": "dependency_and_imports_only_no_online_training_or_robot_control",
              "started_utc": datetime.now(timezone.utc).isoformat(), "workers": []}
    write_json(args.report, report)
    try:
        report["linkage"] = check_linkage(args.prefix)
        for order in ("torch-first", "bridge-first"):
            command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                       "--prefix", str(args.prefix), "--source-repo", str(args.source_repo),
                       "--report", str(args.report), "--worker", order]
            if args.simulation:
                command.append("--simulation")
            completed = subprocess.run(command, capture_output=True, text=True, timeout=180)
            print(completed.stdout, end="", flush=True)
            print(completed.stderr, end="", file=sys.stderr, flush=True)
            record = {"order": order, "returncode": completed.returncode,
                      "stdout": completed.stdout, "stderr": completed.stderr}
            report["workers"].append(record)
            write_json(args.report, report)
            if completed.returncode:
                raise RuntimeError(f"{order} verifier failed with return code {completed.returncode}; "
                                   "negative values indicate a terminating signal")
            results = [line.removeprefix("WORKER_RESULT=") for line in completed.stdout.splitlines()
                       if line.startswith("WORKER_RESULT=")]
            if len(results) != 1:
                raise RuntimeError("Verifier exited without one complete result")
            record["result"] = json.loads(results[0])
        subprocess.run([sys.executable, "-B", "-m", "pip", "check"], check=True)
        report["status"] = "passed"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = repr(error)
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(args.report, report)
    print(f"PASS: both import orders and image/GPU checks. Report: {args.report}", flush=True)


if __name__ == "__main__":
    main()
