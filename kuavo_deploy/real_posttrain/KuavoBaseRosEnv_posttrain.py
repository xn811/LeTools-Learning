#!/usr/bin/env python3
import sys
import time
import traceback

import gymnasium as gym
import numpy as np
import rospy
import torch
from kuavo_humanoid_sdk import DexterousHand, KuavoRobot, KuavoRobotState, KuavoSDK

from kuavo_deploy.config_posttrain import KuavoConfig
from kuavo_deploy.safety.safety_supervisor_posttrain import SafetySupervisor
from kuavo_deploy.utils.logging_utils import setup_logger
from kuavo_deploy.utils.obs_buffer_posttrain import ObsBuffer
from kuavo_deploy.utils.ros_manager import ROSManager
from kuavo_deploy.utils.signal_controller import ControlSignalManager

log_robot = setup_logger("robot")


class KuavoBaseRosEnv(gym.Env):
    """Kuavo机器人ROS环境基类"""

    def __init__(self, config: KuavoConfig):
        self._set_config(config.env)
        inference_cfg = getattr(config, "inference", None)
        if (
            not inference_cfg.safety_enabled
            or self.which_arm != "both"
            or not self.only_arm
            or self.control_mode != "joint"
            or self.direct_to_wbc
            or self.ros_rate <= 0
        ):
            raise ValueError("Real deployment requires supervised bimanual joint control")
        self.safety_supervisor = SafetySupervisor(**inference_cfg.safety)
        self.max_episode_steps = inference_cfg.max_episode_steps

        self.episode_steps = 0

        # 初始化ROS管理器
        self.ros_manager = ROSManager()
        self.control_signal_manager = ControlSignalManager()

        # 初始化其他组件

        self._set_observation_space()
        self._set_action_space()
        self._init_kuavo_sdk()
        self._set_ros_topics()

    def _set_config(self, config_kuavo_env):
        """设置配置参数"""
        self.platform_type = config_kuavo_env.platform_type
        self.ros_rate = config_kuavo_env.ros_rate
        self.control_mode = config_kuavo_env.control_mode
        self.obs_key_map = config_kuavo_env.obs_key_map
        self.only_arm = config_kuavo_env.only_arm
        self.eef_type = config_kuavo_env.eef_type
        self.which_arm = config_kuavo_env.which_arm
        self.direct_to_wbc = config_kuavo_env.direct_to_wbc
        self.qiangnao_dof_needed = config_kuavo_env.qiangnao_dof_needed
        self.qiangnao_base_grip = getattr(config_kuavo_env, "qiangnao_base_grip", False)
        self.is_binary = config_kuavo_env.is_binary
        self.head_init = config_kuavo_env.head_init
        self.arm_init = np.array([0] * 14)

        # 从配置中获取limits部分
        self.limits = config_kuavo_env.limits
        self.obs_key_map = config_kuavo_env.obs_key_map
        self.obs_buffer = ObsBuffer(
            config=config_kuavo_env,
            obs_key_map=self.obs_key_map,
        )
        self.arm_state_keys = config_kuavo_env.arm_state_keys  # observation.state 的key顺序
        self.ratio = config_kuavo_env.ratio
        self.frame_alignment = config_kuavo_env.frame_alignment
        # Reset safety command history for each episode.
        self.last_safety_sent_arm_command = None

    def _set_observation_space(self):
        def bounds(side):
            arm = self.limits["joint_q"][side]
            grip = self.limits["gripper"][side]
            return np.array([*arm[:7], grip[0], *arm[7:], grip[1]], dtype=float)

        self.obs_low, self.obs_high = bounds("min"), bounds("max")

        # -------- 构建图像空间 --------
        obs_spaces = {}
        for key, obs_name in self.obs_key_map.items():
            if any(tag in key for tag in ["cam", "depth"]):
                w, h = obs_name["handle"]["params"]["resize_wh"]
                if "depth" in key:
                    low, high = obs_name["handle"]["params"]["depth_range"]
                    obs_spaces[f"observation.{key}"] = gym.spaces.Box(
                        low=low, high=high, shape=(1, h, w), dtype=np.uint16
                    )
                else:  # cam 类键
                    obs_spaces[f"observation.images.{key}"] = gym.spaces.Box(
                        low=0, high=255, shape=(3, h, w), dtype=np.uint8
                    )

        # -------- 添加 state 空间 --------
        obs_spaces["observation.state"] = gym.spaces.Box(
            low=self.obs_low, high=self.obs_high, dtype=np.float32, shape=(len(self.obs_low),)
        )

        self.observation_space = gym.spaces.Dict(obs_spaces)

    def _set_action_space(self):
        self.action_space = gym.spaces.Box(low=self.obs_low, high=self.obs_high, dtype=np.float64)

    def _init_kuavo_sdk(self):
        """初始化Kuavo SDK"""
        if not KuavoSDK().Init():
            log_robot.error("Init KuavoSDK failed, exit!")
            sys.exit(1)
        self.robot = KuavoRobot()
        self.robot_state = KuavoRobotState()

    def _set_ros_topics(self):
        """设置ROS话题"""
        self.rate = rospy.Rate(self.ros_rate)
        self.qiangnao = DexterousHand()
        self.obs_buffer.wait_buffer_ready()

    def reset(self, **kwargs):
        """重置机器人状态"""
        self.last_safety_sent_arm_command = None
        self.episode_steps = 0
        self._enter_external_control_mode()
        self._reset_head()
        self._reset_eef()

        # === 平均当前观测和位姿 ===
        avg_data = self._compute_average_state(average_num=10)

        # === 更新状态 ===
        self.cur_state = avg_data["state"]
        self.cur_joint_angles_action = avg_data["joint_action"]

        obs = self.get_obs()
        self.sleep_time = 0
        self.average_sleep_time = 0

        return obs, {}

    def _enter_external_control_mode(self):
        self.robot.set_external_control_arm_mode()

    def _reset_head(self):
        if self.head_init is not None:
            self.robot.control_head(*self.head_init)

    def _reset_eef(self):
        self.send_qiangnao_positions([0, 100, 0, 0, 0, 0] * 2)

    def _compute_average_state(self, average_num=10):
        state_sum, joint_sum = None, None

        for i in range(average_num):
            state = self.get_obs()
            fk_joint_angles = np.asarray(self.arm_state["joint_q"])

            if i == 0:
                state_sum = np.array(state["observation.state"], dtype=float)
                joint_sum = np.array(fk_joint_angles, dtype=float)
            else:
                state_sum += np.array(state["observation.state"], dtype=float)
                joint_sum += fk_joint_angles
            time.sleep(0.001)

        # 平均计算
        avg_state = state_sum / average_num
        avg_joint = joint_sum / average_num

        return {
            "state": avg_state,
            "joint_action": avg_joint,
        }

    def check_action(self, action, mode="default"):
        if mode == "default":  # 比较 action_space
            if len(action) != len(self.action_space.low):
                raise ValueError(f"action shape must be {len(self.action_space.low)}")
            if np.any(action < self.action_space.low) or np.any(action > self.action_space.high):
                log_robot.warning(
                    f"action out of range, action: {action}, "
                    f"low: {self.action_space.low}, high: {self.action_space.high}"
                )
                action = np.clip(action, self.action_space.low, self.action_space.high)
            return action

        raise ValueError(f"Unsupported mode: {mode}")

    def step(self, action):
        if self.max_episode_steps is not None and self.episode_steps >= self.max_episode_steps:
            raise RuntimeError("episode step limit reached; reset before sending another action")
        t0 = time.time()
        log_robot.info(f"action: {action}")
        if self.safety_supervisor is not None:
            try:
                q_actual = self.safety_supervisor._arm14(
                    self.robot_state.arm_joint_state().position,
                    "actual_feedback",
                )

                last_sent = getattr(
                    self,
                    "last_safety_sent_arm_command",
                    None,
                )

                if last_sent is None:
                    # Validate the whole startup move. safe_control_arm still
                    # checks each ramp command with the original step limits.
                    results = [
                        self.safety_supervisor.check_startup_target(
                            self.safety_supervisor.parse_action(action),
                            q_actual,
                        )
                    ]

                else:
                    # Check model command continuity.
                    continuity_result = self.safety_supervisor.check_command_continuity(
                        action,
                        last_sent,
                    )

                    # Independently check tracking.
                    tracking_result = self.safety_supervisor.check_tracking(
                        last_sent,
                        q_actual,
                    )

                    results = [
                        continuity_result,
                        tracking_result,
                    ]

            except Exception as exc:
                raise RuntimeError(f"Safety check failed; refusing action: {exc}") from exc

            for result in results:
                if not result.safe:
                    details = result.details

                    log_robot.critical(
                        "Action safety violation: task=%s reason=%s joints=%s delta_q=%s limits=%s",
                        self.safety_supervisor.task_name,
                        result.reason,
                        details.get("violating_joint_names", []),
                        details.get("delta_q"),
                        details.get("delta_q_limit"),
                    )

                    raise RuntimeError("Action rejected by SafetySupervisor; robot command was not sent")
        # check clip action in action space
        action = self.check_action(action, mode="default")
        t1 = time.time()
        log_robot.info(f"clip action: {action}, check time: {t1 - t0:.3f}s")

        t2 = time.time()
        self.exec_action(action)
        self.rate.sleep()
        self._record_sleep_time(t2)
        t3 = time.time()
        obs = self.get_obs()
        t4 = time.time()
        log_robot.info(f"get obs time: {t4 - t3:.3f}s")

        # === 6. 奖励与返回 ===
        reward = self.compute_reward()
        self.episode_steps += 1
        truncated = self.max_episode_steps is not None and self.episode_steps >= self.max_episode_steps
        return obs, reward, False, truncated, {}

    def _record_sleep_time(self, t_start):
        self.sleep_time = time.time() - t_start
        self.average_sleep_time += self.sleep_time
        log_robot.info(f"rate.sleep time: {self.sleep_time:.3f}s")

    def safe_control_arm(self, target_position):
        guard = self.safety_supervisor
        if (
            guard is None
            or guard.startup_max_deviation is None
            or self.last_safety_sent_arm_command is not None
        ):
            return self._send_checked_arm_command(target_position)

        actual = guard._arm14(self.robot_state.arm_joint_state().position, "actual_feedback")
        waypoints = guard.plan_startup(target_position, actual)
        # The demonstration-derived command limits are for 10 Hz. Do not
        # accelerate the startup ramp when the configured policy rate is higher.
        interval = 1.0 / min(float(self.ros_rate), 10.0)
        log_robot.info(
            "Startup arm ramp: points=%s interval=%.3fs max_deviation=%.3frad; "
            "command and tracking limits remain enabled",
            len(waypoints),
            interval,
            guard.startup_max_deviation,
        )
        for waypoint in waypoints:
            if rospy.is_shutdown() or not self.control_signal_manager.check_control_signals():
                raise RuntimeError("Startup arm ramp interrupted; no further command sent")
            if not self._send_checked_arm_command(waypoint):
                raise RuntimeError("Startup arm ramp command was not sent")
            time.sleep(interval)

        if rospy.is_shutdown() or not self.control_signal_manager.check_control_signals():
            raise RuntimeError("Startup arm ramp interrupted before end-effector command")
        result = guard.check_tracking(
            self.last_safety_sent_arm_command,
            self.robot_state.arm_joint_state().position,
        )
        if not result.safe:
            raise RuntimeError(
                f"Startup arm ramp tracking failed: {result.reason}; "
                f"joints={result.details.get('violating_joint_names')}"
            )
        return True

    def send_arm_trajectory_point(self, target_position, period_s):
        """Check a go/back trajectory point at its playback cadence before sending it."""
        if not np.isfinite(period_s) or period_s <= 0:
            raise ValueError("Expected a positive trajectory period")
        # limits are per 10 Hz control step. Scale the command change only.
        scale = min(1.0, period_s * 10)
        if not self._send_checked_arm_command(target_position, continuity_scale=scale):
            raise RuntimeError("Arm trajectory command was not sent")

    def _send_checked_arm_command(self, target_position, *, continuity_scale=1.0):

        target_position = np.asarray(
            target_position,
            dtype=np.float64,
        )

        if self.safety_supervisor is not None:
            step_limits = None
            if self.qiangnao_base_grip:
                target_position = self.safety_supervisor._arm14(target_position, "arm_command")
                bounds = self.limits["joint_q"]
                if np.any((target_position < bounds["min"]) | (target_position > bounds["max"])):
                    raise RuntimeError("Final arm command exceeds configured joint limits")
                step_limits = self.safety_supervisor.delta_q_limit * continuity_scale

            q_actual = self.safety_supervisor._arm14(
                self.robot_state.arm_joint_state().position,
                "actual_feedback",
            )

            previous = getattr(
                self,
                "last_safety_sent_arm_command",
                None,
            )

            if previous is None:
                result = self.safety_supervisor._compare(
                    target_position,
                    q_actual,
                    "initial_target_deviation_limit_exceeded",
                    limits=step_limits,
                )
                results = [result]

            else:
                continuity_result = self.safety_supervisor._compare(
                    target_position,
                    previous,
                    "final_command_continuity_limit_exceeded",
                    limits=step_limits,
                )

                tracking_result = self.safety_supervisor.check_tracking(
                    previous,
                    q_actual,
                )

                results = [
                    continuity_result,
                    tracking_result,
                ]

            for result in results:
                if not result.safe:
                    raise RuntimeError(
                        f"Final arm command rejected: "
                        f"{result.reason}; "
                        f"joints={result.details.get('violating_joint_names')}"
                    )

        if rospy.is_shutdown() or not self.control_signal_manager.check_control_signals():
            raise RuntimeError("Arm command interrupted")
        try:
            sent = self.robot.control_arm_joint_positions(target_position)
            if self.qiangnao_base_grip and sent is False:
                return False

            if self.safety_supervisor is not None:
                # SDK returned without an exception.
                # This is NOT hardware execution acknowledgment.
                self.last_safety_sent_arm_command = target_position.copy()
            return True

        except RuntimeError as e:
            if "must be in stance state" in str(e):
                log_robot.warning("无法发送手臂命令：机器人当前状态不允许")
                return False
            else:
                raise

    def exec_action(self, action):
        target_position = np.concatenate((action[:7], action[8:15]))
        if self.safe_control_arm(target_position) is False:
            raise RuntimeError("Arm command was not sent, aborting the control step")
        self._control_eef(action[7], action[15])

    def _control_eef(self, left_eef, right_eef):
        left, right = left_eef * 100, right_eef * 100
        self.send_qiangnao_positions([left, 100, *([left] * 4), right, 100, *([right] * 4)])

    def send_qiangnao_positions(self, positions):
        target = np.asarray(positions, dtype=np.float64)
        if target.shape != (12,) or not np.isfinite(target).all():
            raise ValueError("Expected 12 finite Qiangnao hand channels")
        if rospy.is_shutdown() or not self.control_signal_manager.check_control_signals():
            raise RuntimeError("Hand command interrupted")
        target = np.clip(target, 0, 100)
        if self.qiangnao.control(target_positions=target) is False:
            raise RuntimeError("Qiangnao command was not sent")
        return target

    def compute_reward(self):
        """计算奖励"""
        return 0

    def get_obs(self):
        """获取观测图像及state等"""
        obs = {}
        self.arm_state = {}

        if self.frame_alignment:
            obs_from_buffer = self.obs_buffer.get_aligned_obs(
                reference_keys=None, max_dt=1 / self.ros_rate, ratio=self.ratio
            )
            if obs_from_buffer is None or not all(v is not None for v in obs_from_buffer.values()):
                obs_from_buffer = self.obs_buffer.get_aligned_obs(
                    reference_keys=None, max_dt=float("inf"), ratio=self.ratio
                )
        else:
            obs_from_buffer = self.obs_buffer.get_latest_obs()

        for key in ("head_cam_h", "wrist_cam_l", "wrist_cam_r"):
            obs["observation.images." + key] = obs_from_buffer[key]
        self.arm_state = {key: obs_from_buffer[key] for key in ("joint_q", "gripper")}
        joint, grip = self.arm_state.values()
        if len(joint) != 14 or len(grip) != 2:
            raise ValueError("Invalid arm or grip feedback")
        state = np.array([*joint[:7], grip[0], *joint[7:], grip[1]], dtype=np.float32)
        if not np.isfinite(state).all():
            raise ValueError("Non-finite robot feedback")
        obs["observation.state"] = torch.from_numpy(state).unsqueeze(0)
        return obs

    def close(self):
        """关闭环境，释放资源"""
        log_robot.info("Closing KuavoBaseRosEnv...")
        try:
            if hasattr(self, "obs_buffer"):
                self.obs_buffer.stop_subscribers()
                if hasattr(self.obs_buffer, "obs_buffer_data"):
                    for k in self.obs_buffer.obs_buffer_data:
                        self.obs_buffer.obs_buffer_data[k]["data"].clear()
                        self.obs_buffer.obs_buffer_data[k]["timestamp"].clear()
                if hasattr(self.obs_buffer, "ros_manager"):
                    self.obs_buffer.ros_manager = None
                if hasattr(self.obs_buffer, "control_signal_manager"):
                    self.obs_buffer.control_signal_manager = None
                del self.obs_buffer

            if hasattr(self, "ros_manager"):
                self.ros_manager.close()
            if hasattr(self, "control_signal_manager"):
                self.control_signal_manager.close()
            log_robot.info("KuavoBaseRosEnv closed successfully.")
        except Exception as e:
            log_robot.error(f"Error closing KuavoBaseRosEnv: {e}")
            traceback.print_exc()

    def __enter__(self):
        """上下文管理器入口"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.close()
