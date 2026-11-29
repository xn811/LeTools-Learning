"""Task1 simulation backend selected through the explicit task registry."""

from .chunk_env import ChunkEnvironment
from ..rewards.sim_icra_task1 import SimICRATask1Reward
from ..tasks.registry import require_simulation
from ..config import algorithm_gamma


class SimICRATask1Environment(ChunkEnvironment):
    def __init__(self, cfg, adapter, *, task_definition, deployment):
        require_simulation(cfg["environment"], "ICRA Task1 simulation backend")
        task_definition.validate_deployment(deployment, adapter.spec, cfg["environment"])
        from .sim_ros_bridge import KuavoROSBridge

        bridge = KuavoROSBridge(deployment, cfg["environment"])
        super().__init__(
            bridge, adapter.spec, adapter.feature_shapes,
            SimICRATask1Reward(**cfg["reward"]), cfg["environment"], algorithm_gamma(cfg)
        )
