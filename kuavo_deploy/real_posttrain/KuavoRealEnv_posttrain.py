#!/usr/bin/env python3
from kuavo_deploy.real_posttrain.KuavoBaseRosEnv_posttrain import KuavoBaseRosEnv


class KuavoRealEnv(KuavoBaseRosEnv):
    def compute_reward(self):
        return 0
