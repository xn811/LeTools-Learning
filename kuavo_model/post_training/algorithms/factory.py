"""Small construction boundary; existing PPO trainer and collectors remain intact."""


def create_training_components(cfg, adapter, objective):
    if cfg["rl"]["algorithm"] == "sac":
        from .sac.networks import TwinQCritic
        from .sac.trainer import SACTrainer

        critic = TwinQCritic(adapter, cfg["critic"])
        return critic, SACTrainer(adapter, critic, objective, cfg)
    from ..common.critics import ValueCritic
    from .ppo.trainer import PPOTrainer

    critic = ValueCritic(adapter, cfg["critic"]["hidden_dims"], cfg["critic"]["freeze_encoder"])
    return critic, PPOTrainer(adapter, critic, objective, cfg)
