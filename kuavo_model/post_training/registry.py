"""Select actor and RL objective; environment/task selection lives in tasks.registry."""

def create_policy_and_objective(cfg):
    if cfg["rl"]["algorithm"] != "ppo" or cfg["rl"]["advantage"] != "gae":
        raise NotImplementedError("Only online PPO with GAE is implemented")
    if cfg["policy"]["type"] == "diffusion":
        from .policies.diffusion.adapter import DiffusionAdapter
        from .algorithms.ppo.diffusion_ppo import DiffusionPPO
        adapter, objective = DiffusionAdapter(cfg), DiffusionPPO()
        if not adapter.capabilities.denoising_step_log_prob:
            raise TypeError("Diffusion PPO requires denoising-step likelihoods")
    else:
        raise ValueError(f"Unsupported policy: {cfg['policy']['type']}")
    if cfg["ppo"]["entropy_coef"] > 0 and not adapter.capabilities.trainable_entropy:
        raise ValueError("Native fixed-variance DDPM has no trainable entropy; set entropy_coef=0")
    if not adapter.capabilities.native_checkpoint_export:
        raise TypeError("The selected actor cannot be exported for the original deployment path")
    return adapter, objective
