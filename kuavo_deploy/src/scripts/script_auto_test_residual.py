"""Run residual deployment evaluation with the existing simulation controller."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("auto_test",))
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    from kuavo_deploy.config import load_kuavo_config

    config = load_kuavo_config(args.config)
    if config.env.inference_env != "sim" or config.env.real:
        raise ValueError(
            "Residual auto-test requires an explicit simulation deployment config"
        )
    from kuavo_model.post_training.environments.sim_sdk_compat import (
        install_simulation_sdk_compatibility,
    )

    install_simulation_sdk_compatibility()
    from kuavo_deploy.src.scripts.script_auto_test import ArmMove, log_robot

    controller = ArmMove(config)
    # Import the episode callbacks after the controller initializes rospy.
    from kuavo_deploy.src.eval.sim_auto_test_residual import kuavo_eval_autotest

    log_robot.info(f"使用配置文件: {args.config}")
    log_robot.info(f"执行任务: {args.task}")
    kuavo_eval_autotest(controller.config)


if __name__ == "__main__":
    main()
