"""Publish the right-hand command phase from standalone masked deployment."""

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import rospy
from std_msgs.msg import UInt8

from kuavo_deploy.real_posttrain.KuavoRealEnv_posttrain import KuavoRealEnv
from kuavo_deploy.utils.logging_utils import setup_logger

log_robot = setup_logger("robot")


class GraspPhase(IntEnum):
    INITIAL = 0
    PRE_GRASP = 1
    GRASP = 2


@dataclass(frozen=True)
class GraspPhaseConfig:
    close_threshold: float
    topic: str

    def __post_init__(self):
        if not math.isfinite(self.close_threshold) or not 0 < self.close_threshold < 1:
            raise ValueError("grasp_phase.close_threshold must be between 0 and 1")
        if not isinstance(self.topic, str) or not self.topic.strip():
            raise ValueError("grasp_phase.topic must be a nonempty ROS topic")


class KuavoRealEnvMasked(KuavoRealEnv):
    def __init__(self, config, phase_config):
        self.phase_config = phase_config
        self.grasp_phase = GraspPhase.INITIAL
        self.hand_command_index = 0
        super().__init__(config)
        self.grasp_phase_publisher = self.ros_manager.register_publisher(
            phase_config.topic, UInt8, queue_size=10
        )

    def reset(self, **kwargs):
        self.hand_command_index = 0
        self._emit_phase(GraspPhase.INITIAL, source="episode_reset")
        return super().reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return obs, reward, terminated, truncated, {**info, "grasp_phase": int(self.grasp_phase)}

    def close(self):
        try:
            if not rospy.is_shutdown():
                self._emit_phase(GraspPhase.INITIAL, source="episode_end")
        finally:
            super().close()

    def _reset_eef(self):
        self._send_hand_command(0.0, 0.0, source="hand_reset")

    def _control_eef(self, left_eef, right_eef):
        self._send_hand_command(left_eef, right_eef, source="policy")

    def _phase_for_command(self, g_cmd):
        if self.grasp_phase == GraspPhase.GRASP or g_cmd > self.phase_config.close_threshold:
            return GraspPhase.GRASP
        return GraspPhase.PRE_GRASP

    def _send_hand_command(self, left_eef, right_eef, *, source):
        # Expand the scalars as in KuavoBaseRosEnv before passing them to the SDK.
        left, right = left_eef * 100, right_eef * 100
        target_positions = np.array([left, 100, *([left] * 4), right, 100, *([right] * 4)])
        g_cmd = float(np.clip(right_eef, 0.0, 1.0))
        phase = self._phase_for_command(g_cmd)
        target_positions = self.send_qiangnao_positions(target_positions)
        self.hand_command_index += 1
        self._emit_phase(phase, source=source, g_cmd=g_cmd, right_command=target_positions[6:])

    def _emit_phase(self, phase, *, source, g_cmd=None, right_command=None):
        previous = self.grasp_phase
        self.grasp_phase = phase
        self.grasp_phase_publisher.publish(UInt8(data=int(phase)))
        log_robot.info(
            "grasp_phase=%d (%s) previous_phase=%d hand_command_index=%d source=%s "
            "g_cmd=%s right_hand_command=%s",
            phase,
            phase.name.lower(),
            previous,
            self.hand_command_index,
            source,
            g_cmd,
            right_command.tolist() if right_command is not None else None,
        )
