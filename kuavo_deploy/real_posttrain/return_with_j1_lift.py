"""Lift both shoulders before the real post-training menu returns to the go bag."""

import time

import numpy as np

RETURN_TASKS = ("back_to_gobag_first_frame", "back_to_gobag_last_frame")
SHOULDERS = [0, 7]
LIFT_RAD = np.deg2rad(-10.0)
PERIOD_S = 0.1
MIN_LIFT_RAD = np.deg2rad(5.0)


def arm_angles(values):
    angles = np.asarray(values, dtype=float)
    if angles.shape != (14,) or not np.isfinite(angles).all():
        raise ValueError("回位需要 14 个有效的双臂关节角")
    return angles


def return_to_go_bag(motion, task, log, is_shutdown):
    def can_move():
        return not is_shutdown() and motion._check_control_signals() and not is_shutdown()

    def move_to(target, steps, label, *, current=None, lift_from=None):
        if not can_move():
            return False
        if current is None:
            current = arm_angles(motion._get_current_joint_angles())
        log.info("%s，目标左/右 J1 (deg): %s", label, np.rad2deg(target[SHOULDERS]).tolist())
        for waypoint in motion._arm_interpolate_joint(current, target, steps=steps):
            if not can_move():
                return False
            motion._pub_arm_traj(waypoint, period_s=PERIOD_S)
            time.sleep(PERIOD_S)

        deadline = time.monotonic() + 2.0
        while can_move():
            actual = arm_angles(motion._get_current_joint_angles())
            tracking = motion.env.safety_supervisor.check_tracking(target, actual)
            lifted = lift_from is None or np.all(lift_from[SHOULDERS] - actual[SHOULDERS] >= MIN_LIFT_RAD)
            if tracking.safe and lifted:
                log.info(
                    "%s通过跟踪检查，实测左/右 J1 (deg): %s", label, np.rad2deg(actual[SHOULDERS]).tolist()
                )
                return True
            if time.monotonic() >= deadline:
                actual_degrees = np.rad2deg(actual[SHOULDERS]).round(2).tolist()
                target_degrees = np.rad2deg(target[SHOULDERS]).round(2).tolist()
                reason = tracking.reason if not tracking.safe else "双臂 J1 实测抬升不足 5°"
                raise RuntimeError(
                    f"{label}：{reason}。左/右 J1 实测 {actual_degrees}°，目标 {target_degrees}°，停止回位"
                )
            time.sleep(PERIOD_S)
        return False

    if not can_move():
        return False
    messages = motion.msg_dict_of_list.get("/kuavo_arm_traj")
    if not messages:
        raise ValueError("startbag 没有 /kuavo_arm_traj，无法回位")
    end = arm_angles(np.deg2rad(messages[-1].position))
    lift = np.zeros(14)
    lift[SHOULDERS] = LIFT_RAD
    raised_end = end + lift
    bounds = motion.env.limits["joint_q"]

    def check_limits(target):
        if np.any((target < bounds["min"]) | (target > bounds["max"])):
            raise ValueError("J1 抬手回位目标超出部署关节限位")

    check_limits(raised_end)
    check_limits(end)
    time.sleep(1.0)
    if not can_move():
        return False
    start = arm_angles(motion._get_current_joint_angles())
    raised_start = start + lift
    check_limits(raised_start)
    if task == "back_to_gobag_last_frame":
        motion.env.send_qiangnao_positions(np.zeros(12))

    if not move_to(raised_start, 30, "双臂 J1 各减 10° 抬手", current=start, lift_from=start):
        return False
    if not move_to(raised_end, 100, "保持 J1 偏移，回到 startbag 工作位上方", lift_from=end):
        return False
    if not move_to(end, 30, "恢复 startbag 末帧的 J1"):
        return False
    if task == "back_to_gobag_first_frame":
        if not can_move():
            return False
        if not motion.play_bag(go_bag=motion.bag_path, reverse=True):
            return False
        return move_to(np.zeros(14), 100, "回到双臂零位")
    return True
