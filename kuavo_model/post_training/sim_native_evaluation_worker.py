"""One isolated invocation of the unchanged LeTools simulation evaluator."""

import argparse
from pathlib import Path
import runpy
import sys

import yaml

from .bootstrap import configure_source_repo
from .tasks.registry import require_simulation_deployment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    source = configure_source_repo(args.source_repo)
    config = Path(args.config).resolve(strict=True)
    data = yaml.safe_load(config.read_text())
    require_simulation_deployment(data.get("env", {}), "Native batch evaluator")
    import rosservice
    if rosservice.get_service_uri("/simulator/init"):
        raise RuntimeError("/simulator/init is owned by another collector/evaluator; do not run two consumers")
    from .environments.sim_sdk_compat import install_simulation_sdk_compatibility
    print("SDK compatibility:", install_simulation_sdk_compatibility(), flush=True)
    script = source / "kuavo_deploy/src/scripts/script_auto_test.py"
    sys.argv = [str(script), "--task", "auto_test", "--config", str(config)]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
