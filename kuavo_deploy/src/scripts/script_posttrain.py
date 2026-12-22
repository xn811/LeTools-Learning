"""One isolated real deployment task. Started by the menu."""

import argparse
import logging
import os
import signal
import sys
import time
from pathlib import Path
from threading import Event, Thread

import numpy as np
import yaml

from kuavo_data.posttrain.recording import EpisodeRecorder
from kuavo_deploy.config_posttrain import prepare
from kuavo_deploy.real_posttrain.return_with_j1_lift import (
    RETURN_TASKS,
    arm_angles,
    return_to_go_bag,
)
from kuavo_deploy.src.eval.real_single_test_posttrain import (
    capture_rollout,
    classify_error,
)
from kuavo_deploy.utils.exploration import exploration_for


class ArmMove:
    def __init__(self, env, path, control):
        import rosbag

        self.env = env
        self.control = control
        self.bag_path = path
        self.msg_dict_of_list = {}
        with rosbag.Bag(path) as bag:
            for topic, msg, _ in bag.read_messages(
                topics=["/kuavo_arm_traj", "/control_robot_hand_position"]
            ):
                self.msg_dict_of_list.setdefault(topic, []).append(msg)
        if not self.msg_dict_of_list.get("/kuavo_arm_traj"):
            raise ValueError("Missing /kuavo_arm_traj in startbag")

    def _check_control_signals(self):
        return not self.control()

    def _get_current_joint_angles(self):
        return arm_angles(self.env.robot_state.arm_joint_state().position)

    def _arm_interpolate_joint(self, start, end, steps):
        return np.linspace(arm_angles(start), arm_angles(end), steps + 1)[1:]

    def _pub_arm_traj(self, waypoint, period_s):
        self.env.send_arm_trajectory_point(arm_angles(waypoint), period_s)

    def go(self):
        first = np.deg2rad(self.msg_dict_of_list["/kuavo_arm_traj"][0].position)
        for q in self._arm_interpolate_joint(self._get_current_joint_angles(), first, 100):
            if self.control():
                return False
            self._pub_arm_traj(q, 0.1)
            time.sleep(0.1)
        return self.play_bag(self.bag_path)

    def play_bag(self, go_bag, reverse=False):
        import rospy

        if go_bag != self.bag_path:
            raise ValueError("Unexpected trajectory path")
        length = max(map(len, self.msg_dict_of_list.values()))
        previous = {}
        rate = rospy.Rate(100)
        for i in range(length):
            for topic, sequence in self.msg_dict_of_list.items():
                if self.control():
                    return False
                index = i * len(sequence) // length
                if index == previous.get(topic):
                    continue
                previous[topic] = index
                msg = sequence[-1 - index if reverse else index]
                if topic == "/kuavo_arm_traj":
                    self._pub_arm_traj(np.deg2rad(msg.position), 0.01)
                else:
                    hands = [
                        np.frombuffer(v, dtype=np.uint8)
                        for v in (msg.left_hand_position, msg.right_hand_position)
                    ]
                    self.env.send_qiangnao_positions(np.concatenate(hands))
            rate.sleep()
        return True


def execute(args, recorder):
    folder = args.episode
    cfg = yaml.safe_load((folder / "post_train.yaml").read_text())
    config = prepare(cfg)
    gone, paused, stopped = Event(), Event(), Event()

    def watch():
        with os.fdopen(args.parent_fd, "rb") as stream:
            stream.read()
        gone.set()
        stopped.set()

    Thread(target=watch, daemon=True).start()
    signal.signal(signal.SIGUSR1, lambda *_: paused.clear() if paused.is_set() else paused.set())
    signal.signal(signal.SIGUSR2, lambda *_: stopped.set())
    import rospy

    from kuavo_deploy.real_posttrain.KuavoRealEnv_posttrain import KuavoRealEnv

    rospy.init_node("kuavo_posttrain", anonymous=True)
    if gone.is_set() or (folder / "stop.request").exists():
        return "controller_disconnected"
    if args.task == "run" and cfg.get("grasp_phase") is not None:
        from kuavo_deploy.real_posttrain.KuavoRealEnv_masked import (
            GraspPhaseConfig,
            KuavoRealEnvMasked,
        )

        env = KuavoRealEnvMasked(config, GraspPhaseConfig(**cfg["grasp_phase"]))
    else:
        env = KuavoRealEnv(config)

    def control():
        while True:
            if gone.is_set():
                return "controller_disconnected"
            if stopped.is_set() or (folder / "stop.request").exists():
                return "operator_stop"
            if rospy.is_shutdown():
                return "ros_shutdown"
            if env.control_signal_manager.stop_flag.is_set():
                return "ros_stop"
            if not (paused.is_set() or env.control_signal_manager.pause_flag.is_set()):
                return None
            time.sleep(0.05)

    try:
        # Interrupt startup ramps as well as policy steps.
        env.control_signal_manager.check_control_signals = lambda: control() is None
        (folder / "signals.ready").touch()
        reason = control()
        if reason:
            return reason
        if args.task == "run":
            seed = int.from_bytes(os.urandom(8), "little")
            post = cfg["post_train"]
            return capture_rollout(
                config, env, recorder, exploration_for(post, seed), seed, control, post["record"]
            )
        motion = ArmMove(env, config.inference.go_bag_path, control)
        done = (
            motion.go()
            if args.task == "go"
            else return_to_go_bag(motion, args.task, logging.getLogger("robot"), rospy.is_shutdown)
        )
        if not done:
            raise InterruptedError("Trajectory stopped")
        return "completed"
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["go", "run", *RETURN_TASKS], required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--parent-fd", type=int, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "third_party/lerobot/src"))
    recorder = EpisodeRecorder(args.episode)
    reason, error = "interrupted", None
    try:
        reason = execute(args, recorder)
        print("STOP", reason)
    except Exception as exc:
        reason, error = classify_error(exc, recorder.stage), str(exc)
        raise
    finally:
        if args.task == "run" and args.episode.name.startswith(".pending_"):
            recorder.finish(reason, error)


if __name__ == "__main__":
    main()
