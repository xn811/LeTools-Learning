# Copyright (C) 2025-2026 LejuRobotics.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# ---
#
# This project includes code from LeRobot (https://github.com/huggingface/lerobot),
# which is licensed under the Apache License, Version 2.0.

"""Residual bundle loading with the existing native episode/control/video functions."""

import datetime
import gc
from pathlib import Path
import time
import traceback

import rospy
import torch
from lerobot.utils.random_utils import set_seed
from std_srvs.srv import Trigger

from kuavo_deploy.config import KuavoConfig
from kuavo_deploy.utils.policy_loader import resolve_eval_output_dir
from kuavo_deploy.utils.policy_loader_residual import load_residual_policy_bundle
from kuavo_deploy.src.eval.sim_auto_test import (
    check_control_signals,
    env_init_service,
    init_evt,
    log_model,
    log_robot,
    pause_sub,
    run_single_episode,
    safe_reset_service,
    stop_sub,
    success_evt,
)


def kuavo_eval_autotest(config: KuavoConfig):
    """执行自动测试"""
    cfg = config.inference
    eval_episodes = cfg.eval_episodes
    seed = cfg.seed

    # Setup paths
    if cfg.pretrained_path:
        pretrained_path = Path(cfg.pretrained_path)
    else:
        pretrained_path = Path(
            f"outputs/train/{cfg.task}/{cfg.method}/{cfg.timestamp}/epoch{cfg.epoch}"
        )
    output_directory = resolve_eval_output_dir(pretrained_path, Path("outputs/eval"))
    output_directory.mkdir(parents=True, exist_ok=True)

    # Log evaluation results
    log_file_path = output_directory / "evaluation_autotest.log"

    with log_file_path.open("w") as log_file:
        log_file.write(f"Evaluation Timestamp: {datetime.datetime.now()}\n")
        log_file.write(f"Total Episodes: {eval_episodes}\n")

    # Setup policy and environment (只加载一次)
    set_seed(seed)
    device = torch.device(cfg.device)

    policy, preprocessor, postprocessor, pretrained_model_dir = (
        load_residual_policy_bundle(pretrained_path, device)
    )
    log_model.info(f"Model loaded from {pretrained_model_dir}")
    log_model.info(f"Model type: {policy.config.type}")
    log_model.info(f"Model n_obs_steps: {policy.config.n_obs_steps}")
    log_model.info(f"Model device: {device}")

    # first reset
    reset_service = rospy.ServiceProxy("/simulator/reset", Trigger)
    # Ros service
    init_service = rospy.Service("/simulator/init", Trigger, env_init_service)

    wait_times = 8
    while not init_evt.is_set():
        log_robot.info("Waiting for first env init...")
        if not check_control_signals():
            log_robot.info("🛑 收到停止信号，退出机械臂运动")
            return
        time.sleep(1)
        wait_times -= 1
        if wait_times <= 0:
            break
    safe_reset_service(reset_service)
    init_evt.clear()

    success_count = 0
    for episode in range(eval_episodes):
        while not init_evt.is_set():
            log_robot.info("Waiting for env init...")
            if not check_control_signals():
                log_robot.info("🛑 收到停止信号，退出机械臂运动")
                return
            time.sleep(1)
        try:
            result = run_single_episode(
                config, policy, preprocessor, postprocessor, episode, output_directory
            )
            log_robot.info(
                f"Episode {episode + 1} completed with return code: {result}"
            )

            # 重置policy状态，清理缓存
            policy.reset()

            # 强制垃圾回收和GPU缓存清理
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as e:
            log_robot.error(f"Exception during episode {episode + 1}: {e}")
            log_robot.error(traceback.format_exc())
            result = 0  # Treat as failure
            safe_reset_service(reset_service)
            init_evt.clear()
            success_evt.clear()

            # 异常情况下也要清理内存
            gc.collect()
            torch.cuda.empty_cache()
            break

        # 记录episode结果
        is_success = result == 1
        if is_success:
            success_count += 1
            log_model.info(f"✅ Episode {episode + 1}: Success!")
        else:
            log_model.info(f"❌ Episode {episode + 1}: Failed!")

        with log_file_path.open("a") as log_file:
            log_file.write("\n")
            log_file.write(
                f"Success Count: {success_count} / Already eval episodes: {episode + 1}"
            )

        safe_reset_service(reset_service)
        init_evt.clear()
        success_evt.clear()

    # Display final statistics
    log_model.info("\n" + "=" * 50)
    log_model.info("🎯 Evaluation completed!")
    log_model.info(f"📊 Success count: {success_count}/{eval_episodes}")
    log_model.info(f"📈 Success rate: {success_count / eval_episodes:.2%}")
    log_model.info(f"📁 Videos and logs saved to: {output_directory}")
    log_model.info("=" * 50)
    init_service.shutdown()
    pause_sub.unregister()
    stop_sub.unregister()
