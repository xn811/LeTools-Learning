"""Simulation-only ROS bridge; never use KuavoSimEnv as a real-hardware fallback."""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from .sim_episode_lifecycle import EpisodeLifecycle, bounded_operation
from .sim_faults import SimulationFault, sdk_initialization_fault
from ..tasks.registry import require_simulation


class FreshnessMonitor:
    def __init__(self, env_config, maximum_age):
        import rospy
        from kuavo_deploy.utils.obs_buffer import CompressedImage, JointState, sensorsData, lejuClawState

        self.rospy, self.maximum_age = rospy, float(maximum_age)
        self.lock = threading.Lock()
        self.receipts, self.stamps = {}, {}
        self.subscribers = []
        types = {"CompressedImage": CompressedImage, "JointState": JointState,
                 "sensorsData": sensorsData, "lejuClawState": lejuClawState}
        topics = {}
        for item in env_config.obs_key_map.values():
            if item.get("type") == "computed":
                continue
            topic, kind = item["topic"], item["msg_type"]
            if kind not in types:
                raise ValueError(f"Unsupported observation message type: {kind}")
            if topic in topics and topics[topic] != kind:
                raise ValueError(f"Conflicting message types for {topic}")
            topics[topic] = kind
        self.topics = tuple(topics)
        # Same concrete message types as ObsBuffer; AnyMsg would corrupt shared
        # rospy subscriptions in this process.
        for topic, kind in topics.items():
            self.subscribers.append(rospy.Subscriber(
                topic, types[kind], self._received, callback_args=topic, queue_size=1
            ))

    def _received(self, message, topic):
        header = getattr(message, "header", None)
        stamp = header.stamp.to_sec() if header is not None else None
        with self.lock:
            self.receipts[topic] = time.monotonic()
            self.stamps[topic] = stamp

    def stale(self):
        now, ros_now = time.monotonic(), self.rospy.Time.now().to_sec()
        problems = {}
        with self.lock:
            for topic in self.topics:
                age = now - self.receipts.get(topic, float("-inf"))
                stamp = self.stamps.get(topic)
                header_age = ros_now - stamp if stamp is not None else None
                if age > self.maximum_age or header_age is None or header_age > self.maximum_age or header_age < -0.5:
                    problems[topic] = {"receipt_age": age, "header_age": header_age}
        return problems

    def wait_ready(self, timeout, check_stop):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            check_stop()
            if not self.stale():
                return
            time.sleep(0.05)
        raise SimulationFault(f"Observation topics are missing/stale: {self.stale()}", "stale_observations")

    def close(self):
        for subscriber in self.subscribers:
            subscriber.unregister()
        self.subscribers.clear()


class KuavoROSBridge:
    def __init__(self, deploy_config, settings):
        require_simulation(settings, "KuavoROSBridge")
        if (getattr(deploy_config.env, "real", True) is not False
                or getattr(deploy_config.env, "inference_env", "real") != "sim"):
            raise ValueError("KuavoROSBridge and its SDK compatibility workaround are simulation-only")
        import rospy
        from .sim_sdk_compat import install_simulation_sdk_compatibility

        self.sdk_compatibility = install_simulation_sdk_compatibility()
        if not rospy.core.is_initialized():
            rospy.init_node("letools_post_training", anonymous=True)
        self.config = deploy_config
        self.settings = settings
        self.lifecycle = EpisodeLifecycle(settings)
        self.native_env = None
        self.monitor = None
        self.started_at = None

    def prepare_episode(self, seed=None):
        from kuavo_deploy.kuavo_env.KuavoSimEnv import KuavoSimEnv

        if self.native_env is not None:
            raise RuntimeError("finish_episode must release the previous ROS environment")
        self.lifecycle.await_generation()
        self.monitor = FreshnessMonitor(self.config.env, self.settings["max_observation_age_seconds"])
        try:
            # Task init may precede control-topic readiness. Wait before the
            # SDK's short connection window and check freshness again on reset.
            self.monitor.wait_ready(self.settings["observation_timeout_seconds"], self.lifecycle.check_stop)
            # A fresh native environment has fresh observation, interpolation,
            # filter and SDK references after the simulator generation changed.
            with bounded_operation(self.settings["operation_timeout_seconds"]):
                # Keep a handle even if native initialization raises halfway
                # through registering ROS subscribers.
                self.native_env = KuavoSimEnv.__new__(KuavoSimEnv)
                try:
                    self.native_env.__init__(self.config)
                except RuntimeError as error:
                    fault = sdk_initialization_fault(error)
                    if fault is not None:
                        raise fault from error
                    raise
                observation, _ = self.native_env.reset(seed=seed)
            self.monitor.wait_ready(self.settings["observation_timeout_seconds"], self.lifecycle.check_stop)
            self.check_health()
            return observation
        except BaseException:
            try:
                self._release_native()
            except Exception:
                logging.getLogger("post_training").exception("Cleanup after native initialization failed")
            raise

    def start(self):
        self.check_health()
        self.lifecycle.start()
        self.started_at = time.monotonic()

    def check_health(self):
        with bounded_operation(self.settings["operation_timeout_seconds"]):
            self.lifecycle.assert_generation()
        if self.monitor is not None:
            stale = self.monitor.stale()
            if stale:
                raise SimulationFault(f"Invalid episode: stale ROS observations {stale}", "stale_observations")

    def elapsed(self):
        return 0.0 if self.started_at is None else time.monotonic() - self.started_at

    def success(self, grace=0.0):
        deadline = time.monotonic() + grace
        while not self.lifecycle.success_event.is_set() and time.monotonic() < deadline:
            self.check_health()
            time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
        return self.lifecycle.success_event.is_set()

    def step(self, action):
        self.check_health()
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.native_env.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f"Invalid task1 action shape/values: {action.shape}")
        commanded = np.clip(action, self.native_env.action_space.low, self.native_env.action_space.high)
        with bounded_operation(self.settings["operation_timeout_seconds"]):
            observation, _unused_reward, _unused_term, _unused_trunc, _unused_info = self.native_env.step(commanded.copy())
        self.check_health()
        return observation, {"clipped_action_dimensions": int(np.count_nonzero(commanded != action)),
                             "commanded_action": commanded.tolist()}

    def _release_native(self):
        try:
            if self.native_env is not None:
                try:
                    with bounded_operation(self.settings["operation_timeout_seconds"]):
                        buffer = getattr(self.native_env, "obs_buffer", None)
                        signals = getattr(buffer, "control_signal_manager", None)
                        if signals is not None:
                            signals.close()
                        self.native_env.close()
                finally:
                    self.native_env = None
        finally:
            if self.monitor is not None:
                self.monitor.close()
                self.monitor = None
            self.started_at = None

    def finish_episode(self):
        self.lifecycle.detach_success()
        try:
            self._release_native()
        finally:
            # The new generation waits for /simulator/start during optimization.
            if self.lifecycle.generation_uri is not None:
                self.lifecycle.request_reset(respect_stop=False)

    def close(self):
        try:
            self.finish_episode()
        finally:
            self.lifecycle.close()
