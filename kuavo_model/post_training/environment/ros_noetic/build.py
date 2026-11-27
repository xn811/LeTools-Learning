"""Build private Noetic cv_bridge/tf2_py/roslz4 for Python 3.12 and NumPy 2.

Execute only on Linux, using the target environment's Python. No system install,
sudo, ROS node creation, checkpoint loading, or edits to the source checkout.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import urllib.request


HERE = Path(__file__).resolve().parent
# Only migrate pre-cache artifacts made by this exact published builder version.
# This identifies source code, not a user's machine or a particular build folder.
LEGACY_BOOST_BUILDER_SHA256 = "1e602e2cda067a35c99f0e646e4d78ce5d2fdd48b85a1eb85e1df8ad182e64aa"
LEGACY_BOOST_FUNCTION_SHA256 = "6df17e702857941744b589b33b716086e4e8b8f841db7913a6601945b76368da"


def run(arguments, *, cwd=None, env=None, capture=False):
    arguments = [str(argument) for argument in arguments]
    print("+", shlex.join(arguments), flush=True)
    result = subprocess.run(
        arguments, cwd=cwd, env=env, check=True, text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout.strip() if capture else None


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def ros_environment(prefix):
    result = subprocess.run(
        ["bash", "-c", 'set -e; source "$1/setup.bash" >/dev/null; exec /usr/bin/env -0',
         "post-training-ros", str(prefix)],
        check=True, stdout=subprocess.PIPE,
    )
    environment = {}
    for entry in result.stdout.split(b"\0"):
        if b"=" in entry:
            key, value = entry.split(b"=", 1)
            environment[os.fsdecode(key)] = os.fsdecode(value)
    if environment.get("ROS_DISTRO") != "noetic":
        raise RuntimeError("The selected ROS setup must provide ROS_DISTRO=noetic")
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def inputs(args, environment):
    import numpy

    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("This compatibility recipe currently targets Linux x86_64")
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Run with the target Python 3.12 interpreter")
    if sys.prefix != str(args.runtime_root / "envs/letools_post_training"):
        if Path(sys.prefix).resolve() != (args.runtime_root / "envs/letools_post_training").resolve():
            raise RuntimeError(f"Unexpected Python prefix: {sys.prefix}")
    numpy_parts = numpy.__version__.split(".")
    if int(numpy_parts[0]) != 2 or int(numpy_parts[1]) >= 3:
        raise RuntimeError("The pinned LeRobot requires NumPy >=2.0,<2.3")
    for name in ("git", "cc", "g++", "make", "pkg-config", "cmake", "ldd", "readelf"):
        if not shutil.which(name, path=environment.get("PATH")):
            raise RuntimeError(f"Missing build prerequisite: {name}")
    lock = json.loads((HERE / "sources.lock.json").read_text(encoding="utf-8"))
    run(["pkg-config", "--exists", "rosconsole", "sensor_msgs", "opencv4", "tf2", "liblz4"], env=environment)
    tf2_version = run(["pkg-config", "--modversion", "tf2"], env=environment, capture=True)
    if tf2_version != lock["geometry2"]["version"]:
        raise RuntimeError(
            f"System tf2 is {tf2_version}; this recipe pins matching geometry2 "
            f"{lock['geometry2']['version']}. Record the installed version before selecting another source lock."
        )
    opencv = run(["pkg-config", "--modversion", "opencv4"], env=environment, capture=True)
    if not opencv.startswith("4."):
        raise RuntimeError(f"Expected OpenCV C++ 4.x, found {opencv}")
    libdir = run(["pkg-config", "--variable=libdir", "opencv4"], env=environment, capture=True)
    opencv_cmake = Path(libdir) / "cmake/opencv4"
    if not (opencv_cmake / "OpenCVConfig.cmake").is_file():
        raise FileNotFoundError(f"Expected libopencv-dev CMake config at {opencv_cmake}")
    return {
        "python_executable": str(Path(sys.executable).resolve()),
        "python_version": sys.version,
        "python_prefix": str(Path(sys.prefix).resolve()),
        "python_include": sysconfig.get_path("include"),
        "python_soabi": sysconfig.get_config_var("SOABI"),
        "numpy_version": numpy.__version__,
        "numpy_include": numpy.get_include(),
        "opencv_cpp": opencv,
        "opencv_cmake": str(opencv_cmake),
        "ros_prefix": str(args.ros_prefix),
        "tf2_version": tf2_version,
        "liblz4_version": run(["pkg-config", "--modversion", "liblz4"], env=environment, capture=True),
        "c_compiler": run(["cc", "--version"], env=environment, capture=True).splitlines()[0],
        "rosconsole_version": run(["pkg-config", "--modversion", "rosconsole"], env=environment, capture=True),
        "sensor_msgs_version": run(["pkg-config", "--modversion", "sensor_msgs"], env=environment, capture=True),
        "cmake_version": run(["cmake", "--version"], env=environment, capture=True).splitlines()[0],
        "compiler": run(["g++", "--version"], env=environment, capture=True).splitlines()[0],
        "source_lock": lock,
        "recipe_hashes": {name: sha256(HERE / name) for name in (
            "build.py", "verify.py", "CMakeLists.txt", "patches.json", "sources.lock.json")},
    }


def fetch_boost(lock, cache, sources):
    cached = cache / Path(lock["url"]).name
    if not cached.exists():
        temporary = cached.with_name(cached.name + f".part.{os.getpid()}")
        try:
            print(f"Downloading Boost {lock['version']} from the official archive...", flush=True)
            with urllib.request.urlopen(lock["url"], timeout=60) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if sha256(temporary) != lock["sha256"]:
                raise RuntimeError("Boost download SHA256 mismatch")
            temporary.replace(cached)
        finally:
            temporary.unlink(missing_ok=True)
    if sha256(cached) != lock["sha256"]:
        raise RuntimeError(f"Cached Boost archive has an unexpected hash: {cached}")
    destination = sources / lock["directory"]
    marker = sources / f".{lock['directory']}.extracted"
    if not marker.exists():
        if destination.exists():
            raise RuntimeError(f"Incomplete extraction: move {destination} aside and rerun")
        with tempfile.TemporaryDirectory(prefix=".extract_boost_", dir=sources) as temporary:
            with tarfile.open(cached, "r:bz2") as archive:
                archive.extractall(temporary, filter="data")
            extracted = Path(temporary) / lock["directory"]
            if not (extracted / "bootstrap.sh").is_file():
                raise RuntimeError("Unexpected Boost archive layout")
            extracted.rename(destination)
        marker.write_text(lock["sha256"] + "\n", encoding="utf-8")
    return destination


def fetch_reference(lock, sources, environment, directory):
    destination = sources / directory
    if not destination.exists():
        run(["git", "init", destination], env=environment)
        run(["git", "-C", destination, "remote", "add", "origin", lock["repository"]], env=environment)
    remote = run(["git", "-C", destination, "remote", "get-url", "origin"], env=environment, capture=True)
    if remote != lock["repository"]:
        raise RuntimeError(f"Unexpected source remote: {remote}")
    dirty = run(["git", "-C", destination, "status", "--porcelain"], env=environment, capture=True)
    if dirty:
        raise RuntimeError(f"Reference source was modified; preserve it and use a clean source directory: {destination}")
    run(["git", "-C", destination, "fetch", "--depth", "1", "origin", lock["commit"]], env=environment)
    run(["git", "-C", destination, "checkout", "--detach", "FETCH_HEAD"], env=environment)
    actual = run(["git", "-C", destination, "rev-parse", "HEAD"], env=environment, capture=True)
    if actual != lock["commit"]:
        raise RuntimeError(f"{directory} source commit mismatch: {actual}")
    return destination


def patch_source(source, destination, commit):
    if not destination.exists():
        shutil.copytree(source, destination)
    specification = json.loads((HERE / "patches.json").read_text(encoding="utf-8"))
    if specification["source_commit"] != commit:
        raise RuntimeError("Patch source identity does not match the locked commit")
    changed_files = {change["file"] for change in specification["changes"]}
    # Reset only the patch inputs in this recipe's private work copy.
    for relative in changed_files:
        shutil.copy2(source / relative, destination / relative)
    for change in specification["changes"]:
        file = destination / change["file"]
        updated, matches = re.subn(change["pattern"], lambda _match: change["replacement"],
                                   file.read_text(encoding="utf-8"))
        if matches != change["expected_matches"]:
            raise RuntimeError(f"Patch context mismatch in {file}: {matches} matches")
        file.write_text(updated, encoding="utf-8")


def jam_string(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_boost(source, artifact, args, environment):
    private = artifact / "boost"
    library_dir = private / "lib"
    library_dir.mkdir(parents=True, exist_ok=True)
    configuration = artifact / "boost-user-config.jam"
    compiler = shutil.which("g++", path=environment.get("PATH"))
    configuration.write_text(
        f"using gcc : : {jam_string(compiler)} ;\n"
        f"using python : 3.12 : {jam_string(sys.executable)} : "
        f"{jam_string(sysconfig.get_path('include'))} : {jam_string(sysconfig.get_config_var('LIBDIR'))} ;\n",
        encoding="utf-8",
    )
    if not (source / "b2").is_file():
        run(["bash", source / "bootstrap.sh", "--with-toolset=gcc", "--with-libraries=python",
             f"--with-python={sys.executable}"], cwd=source, env=environment)
    # Bootstrap's generated project config must not select another interpreter.
    (source / "project-config.jam").write_text(
        "# Compiler and Python are supplied by the private --user-config.\n", encoding="utf-8")
    build_dir = artifact / "build/boost"
    # Explicit target: do not build Boost.NumPy, which cv_bridge does not use.
    run([source / "b2", f"--user-config={configuration}", f"--build-dir={build_dir}",
         "--ignore-site-config", "toolset=gcc", "python=3.12", "link=shared", "runtime-link=shared",
         "threading=multi", "variant=release", "cxxstd=14", f"-j{args.jobs}",
         "libs/python/build//boost_python"], cwd=source, env=environment)
    candidates = {path.resolve() for path in build_dir.rglob("libboost_python312.so*") if path.is_file()}
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one Python 3.12 Boost library, found {sorted(map(str, candidates))}")
    built = candidates.pop()
    installed = library_dir / built.name
    shutil.copy2(built, installed)
    alias = library_dir / "libboost_python312.so"
    if alias != installed:
        if alias.is_symlink():
            alias.unlink()
        elif alias.exists():
            raise RuntimeError(f"Unexpected non-symlink Boost alias: {alias}")
        alias.symlink_to(installed.name)
    return installed


def prepare_boost(source, artifact, args, environment, specification):
    """Cache Boost independently of changes to the ROS wrappers and verifier."""
    fields = ("python_executable", "python_version", "python_prefix", "python_include",
              "python_soabi", "compiler")
    identity = {field: specification[field] for field in fields}
    identity["boost_source"] = specification["source_lock"]["boost"]
    identity["compiler_executable"] = shutil.which("g++", path=environment.get("PATH"))
    identity["builder_function_sha256"] = hashlib.sha256(
        inspect.getsource(build_boost).encode("utf-8")).hexdigest()
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    cache = args.runtime_root / "dependencies/boost_python" / key
    metadata_file = cache / "component.json"
    library_name = "libboost_python312.so." + identity["boost_source"]["version"]
    cached_library = cache / library_name
    if metadata_file.exists():
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if metadata.get("identity") != identity or not cached_library.is_file():
            raise RuntimeError(f"Boost component cache metadata mismatch: {cache}")
        if sha256(cached_library) != metadata.get("sha256"):
            raise RuntimeError(f"Boost component cache checksum mismatch: {cache}")
        print(f"Reusing cached Boost.Python for this interpreter: {cached_library}", flush=True)
    else:
        expected_jam = (
            f"using gcc : : {jam_string(identity['compiler_executable'])} ;\n"
            f"using python : 3.12 : {jam_string(sys.executable)} : "
            f"{jam_string(sysconfig.get_path('include'))} : {jam_string(sysconfig.get_config_var('LIBDIR'))} ;\n"
        )
        built = None
        origin = None
        # These are installer-produced artifacts from the same runtime root.
        # Compiler/Python identity, pinned source and exact old builder must agree.
        for old_inputs in sorted((args.runtime_root / "dependencies/ros_noetic").glob("*/inputs.json")):
            if identity["builder_function_sha256"] != LEGACY_BOOST_FUNCTION_SHA256:
                break
            old = json.loads(old_inputs.read_text(encoding="utf-8"))
            if old.get("recipe_hashes", {}).get("build.py") != LEGACY_BOOST_BUILDER_SHA256:
                continue
            if any(old.get(field) != identity[field] for field in fields):
                continue
            if old.get("source_lock", {}).get("boost") != identity["boost_source"]:
                continue
            old_root = old_inputs.parent
            old_jam = old_root / "boost-user-config.jam"
            old_library = old_root / "boost/lib" / library_name
            if (not old_jam.is_file() or old_jam.read_text(encoding="utf-8") != expected_jam
                    or not old_library.is_file()):
                continue
            if not old_library.resolve().is_relative_to((old_root / "boost/lib").resolve()):
                continue
            built, origin = old_library, str(old_root)
            print(f"Migrating matching installer-built Boost.Python: {built}", flush=True)
            break
        if built is None:
            built = build_boost(source, artifact, args, environment)
            origin = "compiled_by_current_recipe"
        cache.mkdir(parents=True, exist_ok=True)
        temporary = cache / (library_name + f".tmp.{os.getpid()}")
        shutil.copy2(built, temporary)
        temporary.replace(cached_library)
        write_json(metadata_file, {"format_version": 1, "identity": identity,
                                   "sha256": sha256(cached_library), "origin": origin})
    destination = artifact / "boost/lib"
    destination.mkdir(parents=True, exist_ok=True)
    installed = destination / library_name
    temporary = destination / (library_name + f".tmp.{os.getpid()}")
    shutil.copy2(cached_library, temporary)
    temporary.replace(installed)
    alias = destination / "libboost_python312.so"
    if alias.is_symlink():
        alias.unlink()
    elif alias.exists():
        raise RuntimeError(f"Unexpected non-symlink Boost alias: {alias}")
    alias.symlink_to(installed.name)
    write_json(artifact / "boost_component.json", {"component_cache": str(cache),
               "sha256": sha256(installed), "identity": identity})
    return installed


def verify(args, artifact, prefix, environment):
    site_packages = prefix / "lib/python3.12/site-packages"
    environment = environment.copy()
    paths = [site_packages, args.source_repo / "third_party/lerobot/src", args.source_repo,
             args.source_repo / "kuavo_model"]
    previous = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join(map(str, paths)) + (os.pathsep + previous if previous else "")
    report = artifact / "verification.json"
    arguments = [sys.executable, "-B", "-u", HERE / "verify.py", "--prefix", prefix,
                 "--source-repo", args.source_repo, "--report", report]
    if args.simulation:
        arguments.append("--simulation")
    run(arguments, cwd=args.runtime_root, env=environment)
    return report


def install_activation_hooks(prefix, ready, numpy_version):
    """Only modify hooks inside this managed environment, never shell profiles."""
    marker = "# Generated by LeTools post_training environment installer."
    conda_prefix = Path(sys.prefix)
    active = conda_prefix / "etc/conda/activate.d/letools_ros_noetic.sh"
    inactive = conda_prefix / "etc/conda/deactivate.d/letools_ros_noetic.sh"
    for hook in (active, inactive):
        if hook.exists() and not hook.read_text(encoding="utf-8").startswith(marker):
            raise RuntimeError(f"Refusing to replace an unmanaged Conda hook: {hook}")
    numpy_check = "from importlib.metadata import version; assert version('numpy') == " + repr(numpy_version)
    activate = f"""{marker}
# Source the system Noetic setup before activating this environment.
if [ ! -f {shlex.quote(str(ready))} ]; then
    printf 'LeTools ROS compatibility build is not verified; rerun install.sh --ros-only.\\n' >&2
    return 1
fi
if ! {shlex.quote(str(conda_prefix / 'bin/python'))} -B -c {shlex.quote(numpy_check)}; then
    printf 'NumPy changed; rebuild the private cv_bridge before ROS use.\\n' >&2
    return 1
fi
if [ "${{_LETOOLS_ROS_HOOK_ACTIVE:-}}" != 1 ]; then
    export _LETOOLS_ROS_OLD_PYTHONPATH_SET="${{PYTHONPATH+x}}"
    export _LETOOLS_ROS_OLD_PYTHONPATH="${{PYTHONPATH-}}"
fi
export PYTHONPATH={shlex.quote(str(prefix / 'lib/python3.12/site-packages'))}"${{_LETOOLS_ROS_OLD_PYTHONPATH:+:${{_LETOOLS_ROS_OLD_PYTHONPATH}}}}"
export _LETOOLS_ROS_HOOK_ACTIVE=1
"""
    deactivate = f"""{marker}
if [ "${{_LETOOLS_ROS_HOOK_ACTIVE:-}}" = 1 ]; then
    if [ "${{_LETOOLS_ROS_OLD_PYTHONPATH_SET:-}}" = x ]; then
        export PYTHONPATH="${{_LETOOLS_ROS_OLD_PYTHONPATH}}"
    else
        unset PYTHONPATH
    fi
fi
unset _LETOOLS_ROS_OLD_PYTHONPATH_SET _LETOOLS_ROS_OLD_PYTHONPATH _LETOOLS_ROS_HOOK_ACTIVE
"""
    for path, contents in ((active, activate), (inactive, deactivate)):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
        temporary.write_text(contents, encoding="utf-8")
        temporary.replace(path)
    print(f"Private compatibility hooks installed inside {conda_prefix}", flush=True)
    return {str(path): sha256(path) for path in (active, inactive)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--ros-prefix", type=Path, default=Path("/opt/ros/noetic"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--simulation", action="store_true",
                        help="Opt into simulation dependency checks; default checks real-hardware dependencies, not training")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for name in ("source_repo", "runtime_root", "ros_prefix"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.runtime_root.is_relative_to(args.source_repo):
        parser.error("--runtime-root must be outside the source checkout")
    if not (args.source_repo / "kuavo_deploy/config.py").is_file():
        parser.error("--source-repo must be the original LeTools checkout")
    environment = ros_environment(args.ros_prefix)
    specification = inputs(args, environment)
    digest = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()[:20]
    artifact = args.runtime_root / "dependencies/ros_noetic" / digest
    prefix = artifact / "cv_bridge"
    current = args.runtime_root / "env_records/ros_noetic_current.json"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    with (artifact.parent / ".build.lock").open("a+") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        ready = artifact / "ready.json"
        if args.verify_only and not ready.exists():
            raise FileNotFoundError(f"No verified build for the current inputs: {artifact}")
        if not ready.exists():
            artifact.mkdir(parents=True, exist_ok=True)
            recorded = artifact / "inputs.json"
            if recorded.exists() and json.loads(recorded.read_text(encoding="utf-8")) != specification:
                raise RuntimeError("Existing build inputs differ; refusing to reuse this artifact directory")
            write_json(recorded, specification)
            cache = args.runtime_root / "dependencies/downloads"
            sources = artifact / "sources"
            cache.mkdir(parents=True, exist_ok=True)
            sources.mkdir(parents=True, exist_ok=True)
            boost_source = fetch_boost(specification["source_lock"]["boost"], cache, sources)
            vision_lock = specification["source_lock"]["vision_opencv"]
            vision_source = fetch_reference(vision_lock, sources, environment, "vision_opencv") / "cv_bridge"
            geometry_lock = specification["source_lock"]["geometry2"]
            geometry_source = fetch_reference(geometry_lock, sources, environment, "geometry2") / "tf2_py"
            ros_comm_lock = specification["source_lock"]["ros_comm"]
            roslz4_source = fetch_reference(ros_comm_lock, sources, environment, "ros_comm") / "utilities/roslz4"
            patched = artifact / "cv_bridge_work"
            patch_source(vision_source, patched, vision_lock["commit"])
            boost_library = prepare_boost(boost_source, artifact, args, environment, specification)
            cmake_build = artifact / "build/cv_bridge"
            run(["cmake", "-S", HERE, "-B", cmake_build,
                 "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_INSTALL_PREFIX={prefix}",
                 f"-DPython3_EXECUTABLE={sys.executable}", f"-DPT_CV_SOURCE={patched}",
                 f"-DPT_TF2_SOURCE={geometry_source}",
                 f"-DPT_ROSLZ4_SOURCE={roslz4_source}",
                 f"-DPT_BOOST_INCLUDE={boost_source}", f"-DPT_BOOST_LIBRARY={boost_library}",
                 f"-DPT_ROS_PREFIX={args.ros_prefix}", f"-DOpenCV_DIR={specification['opencv_cmake']}"],
                env=environment)
            run(["cmake", "--build", cmake_build, "--parallel", args.jobs], env=environment)
            run(["cmake", "--install", cmake_build], env=environment)
        previous_ready = json.loads(ready.read_text(encoding="utf-8")) if ready.exists() else {}
        ready.unlink(missing_ok=True)
        try:
            report = verify(args, artifact, prefix, environment)
            result = {
                "format_version": 1, "verified_utc": datetime.now(timezone.utc).isoformat(),
                "artifact": str(artifact), "prefix": str(prefix), "inputs_sha256": digest,
                "python": sys.executable, "ros_setup": str(args.ros_prefix / "setup.bash"),
                "pythonpath_prepend": str(prefix / "lib/python3.12/site-packages"),
                "simulation": args.simulation, "verification_report": str(report),
                "inference_env": "sim" if args.simulation else "real",
                "verification_scope": "dependencies_and_imports_only",
            }
            if args.verify_only:
                if "activation_hook_hashes" in previous_ready:
                    result["activation_hook_hashes"] = previous_ready["activation_hook_hashes"]
            else:
                result["activation_hook_hashes"] = install_activation_hooks(
                    prefix, ready, specification["numpy_version"])
            write_json(ready, result)
            write_json(current, result)
        except BaseException:
            ready.unlink(missing_ok=True)
            # A stale current pointer must not claim that this artifact is ready.
            if current.exists():
                previous = json.loads(current.read_text(encoding="utf-8"))
                if previous.get("artifact") == str(artifact):
                    current.unlink()
            raise
        print("PASS: private ROS compatibility build verified", flush=True)
        print(f"Current build metadata: {current}", flush=True)


if __name__ == "__main__":
    main()
