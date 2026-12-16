#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
git submodule update --init --depth 1 -- third_party/lerobot
