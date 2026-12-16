from __future__ import annotations


class StrictArmCommands:
    """Make SDK command rejection abort the training rollout."""

    def safe_control_arm(self, target_position):
        if self.robot.control_arm_joint_positions(target_position) is False:
            raise RuntimeError("The Kuavo SDK rejected the arm command")


def make_post_train_env(config, max_episode_steps: int):
    from gymnasium.wrappers import TimeLimit

    from kuavo_deploy.kuavo_env import KuavoRealEnv, KuavoSimEnv

    class PostTrainSimEnv(StrictArmCommands, KuavoSimEnv):
        pass

    class PostTrainRealEnv(StrictArmCommands, KuavoRealEnv):
        pass

    env_cls = PostTrainRealEnv if config.env.real else PostTrainSimEnv
    return TimeLimit(env_cls(config=config), max_episode_steps=max_episode_steps)
