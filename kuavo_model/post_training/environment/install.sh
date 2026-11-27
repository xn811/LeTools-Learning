#!/usr/bin/env bash
# Linux only. Run explicitly with bash; this file is never sourced.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source_repo=""
runtime_root=""
ros_prefix=/opt/ros/noetic
mode=install
simulation=false
resume_install=false
jobs=4

usage() {
    cat <<'HELP'
Usage: bash environment/install.sh --runtime-root PATH [options]
  --source-repo PATH  Original LeTools checkout; otherwise locate it in ancestors.
  --ros-prefix PATH  Existing Noetic installation (default /opt/ros/noetic).
  --simulation       Explicit sim profile: SDK 1.2.2 and KuavoSimEnv import checks.
  --ros-only         Repair ROS compatibility in the existing target environment.
  --verify-only      Verify the existing compatible build; install nothing.
  --resume-install   Continue a failed full installation in the existing prefix.
  --jobs N           Compiler parallelism (default 4).

Environment prefix: RUNTIME_ROOT/envs/letools_post_training
System prerequisites: Conda, ROS Noetic, git, cc, g++, make, pkg-config,
binutils, libopencv-dev, libboost-regex-dev, liblz4-dev.
Builds and records stay outside the Git checkout. No sudo or shell profile edits.
Default profile: real-hardware dependencies, SDK 1.3.3 and KuavoRealEnv imports.
Import checks do not start hardware or implement real online training.
HELP
}

while (($#)); do
    case "$1" in
        --source-repo|--runtime-root|--ros-prefix|--jobs)
            (($# >= 2)) || { usage >&2; exit 2; }
            case "$1" in
                --source-repo) source_repo=$2 ;;
                --runtime-root) runtime_root=$2 ;;
                --ros-prefix) ros_prefix=$2 ;;
                --jobs) jobs=$2 ;;
            esac
            shift 2 ;;
        --simulation) simulation=true; shift ;;
        --ros-only|--verify-only)
            [[ "$mode" == install ]] || { printf 'Choose one installation mode.\n' >&2; exit 2; }
            mode=${1#--}; shift ;;
        --resume-install) resume_install=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ $(uname -s) == Linux ]] || { printf 'Run this installer on Linux.\n' >&2; exit 2; }
[[ -n "$runtime_root" && "$jobs" =~ ^[1-9][0-9]*$ ]] || { usage >&2; exit 2; }
if [[ -z "$source_repo" ]]; then
    source_repo=$script_dir
    while [[ ! -f "$source_repo/kuavo_deploy/config.py" || ! -d "$source_repo/third_party" ]]; do
        [[ "$source_repo" != / ]] || { printf 'Provide --source-repo.\n' >&2; exit 2; }
        source_repo=$(dirname -- "$source_repo")
    done
fi
source_repo=$(realpath -- "$source_repo")
runtime_root=$(realpath -m -- "$runtime_root")
ros_prefix=$(realpath -- "$ros_prefix")
case "$runtime_root/" in
    "$source_repo/"*) printf 'Runtime root must be outside the checkout.\n' >&2; exit 2 ;;
esac
[[ -f "$source_repo/kuavo_deploy/config.py" ]] || { printf 'Invalid source repo.\n' >&2; exit 2; }
[[ -f "$ros_prefix/setup.bash" ]] || { printf 'Missing Noetic setup: %s\n' "$ros_prefix/setup.bash" >&2; exit 2; }
[[ -f "$source_repo/third_party/lerobot/pyproject.toml" ]] || {
    printf 'Initialize the pinned submodule first: git submodule update --init third_party/lerobot\n' >&2
    exit 2
}
for executable in git cc g++ make pkg-config; do
    command -v "$executable" >/dev/null || { printf 'Missing system prerequisite: %s\n' "$executable" >&2; exit 2; }
done

conda_executable=${CONDA_EXE:-}
if [[ -z "$conda_executable" ]]; then
    conda_executable=$(type -P conda || true)
fi
[[ -n "$conda_executable" && -x "$conda_executable" ]] || { printf 'Initialize Conda first.\n' >&2; exit 2; }

mkdir -p -- "$runtime_root/logs" "$runtime_root/env_records"
run_stamp=$(date -u +%Y%m%dT%H%M%SZ)_$$
log_file="$runtime_root/logs/install_environment_${run_stamp}.log"
exec > >(tee "$log_file") 2>&1
trap 'printf "Installation failed at line %s. Log: %s\n" "$LINENO" "$log_file" >&2' ERR

env_prefix="$runtime_root/envs/letools_post_training"
target_run() {
    "$conda_executable" run --no-capture-output --prefix "$env_prefix" "$@"
}
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
deployment_mode=real
[[ "$simulation" == false ]] || deployment_mode=sim
printf 'Install mode: %s; dependency profile: %s (imports only)\n' "$mode" "$deployment_mode"

if [[ "$mode" == install ]]; then
    if [[ -e "$env_prefix" ]]; then
        [[ "$resume_install" == true && -x "$env_prefix/bin/python" ]] || {
            printf 'Environment exists. Use --ros-only, --verify-only, or --resume-install.\n' >&2
            exit 2
        }
    else
        "$conda_executable" create --prefix "$env_prefix" --no-default-packages python=3.12 pip -y
    fi
    "$conda_executable" install --prefix "$env_prefix" ffmpeg=6.1.1 pyaudio -y
    cd -- "$source_repo"
    target_run python -B -m pip install \
        -r "$source_repo/requirements.txt" \
        -e "$source_repo/third_party/lerobot[training,dataset,diffusion]" \
        'pyarrow==21.0.0' \
        -r "$script_dir/../requirements.txt"
else
    [[ -x "$env_prefix/bin/python" ]] || { printf 'Missing target environment: %s\n' "$env_prefix" >&2; exit 2; }
fi

if [[ "$simulation" == true && "$mode" != verify-only ]]; then
    target_run python -B -m pip install 'kuavo_humanoid_sdk==1.2.2'
fi
target_run python -B -m pip check

build_args=(--source-repo "$source_repo" --runtime-root "$runtime_root" --ros-prefix "$ros_prefix" --jobs "$jobs")
[[ "$simulation" == false ]] || build_args+=(--simulation)
[[ "$mode" != verify-only ]] || build_args+=(--verify-only)
cd -- "$runtime_root"
target_run python -B -u "$script_dir/ros_noetic/build.py" "${build_args[@]}"

# Preserve earlier snapshots. Write a new record set only after verification.
record_dir="$runtime_root/env_records/environment_${run_stamp}"
mkdir -p -- "$record_dir"
target_run python -B -m pip freeze --all > "$record_dir/pip_freeze.txt"
"$conda_executable" list --prefix "$env_prefix" --explicit > "$record_dir/conda_explicit.txt"
target_run python -B -m pip check > "$record_dir/pip_check.txt"
git -C "$source_repo" rev-parse HEAD > "$record_dir/letools_commit.txt"
git -C "$source_repo" submodule status third_party/lerobot > "$record_dir/submodule_commits.txt"
printf 'PASS: environment installation and compatibility checks. Records: %s\n' "$record_dir"
printf 'Compatibility activation instructions: %s\n' "$runtime_root/env_records/ros_noetic_current.json"
