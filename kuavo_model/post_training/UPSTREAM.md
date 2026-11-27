# 实现来源、许可与扩展边界

本版通过 LeTools 原生策略/处理器/部署加载器接入 Diffusion Policy，独立实现在线
GAE/PPO 的采集、优化、保存与恢复。没有导入旧 BPPO/flywheel 训练主循环，也不发布
其他项目的完整源码、资产或历史运行脚本。派生实现沿用父仓库 GPL-3.0-or-later
及原署名要求，LeRobot、ROS、Boost 等上游依赖继续适用各自许可证。

## LeTools 与 LeRobot

- [LeTools-Learning](https://github.com/LejuRobotics/LeTools-Learning)：原生模型加载、
  预处理/后处理、ROS 部署与任务接口；父提交记录见
  [sim_source_revisions.json](environment/sim_source_revisions.json)。记录提交不证明工作树无修改。
- 固定 [LeRobot 提交](https://github.com/huggingface/lerobot/tree/a07f22e22ce88cddff1f6eddced9ea008fbfc37c)：
  复用 DiffusionPolicy、原生 processor pipeline 与 DiffusionModel conditioning。
  不将持续更新的 main 当作已验证版本。LeRobot 为 Apache-2.0 许可。
- 既有 LeTools BPPO 的 scheduler_logprob.py 提供 DDPM 均值/方差与 t=0 处理参考；
  新 scheduler 使用原 diffusers.step 的真实随机转移，不改变采样方差。
- 既有 checkpoint_export.py 与 flywheel generation gate 提供组织参考；本模块增加
  完整训练状态的原子提交、原生动作 roundtrip 和独立生命周期管理，不导入其私有实现。

实际参考文件内容指纹：

```text
d5ad2dac548a585722bd51d60221e36148e15d42f419d98d4463fa48e644a5d2  kuavo_model/rl100_bridge/dp_nodepth/bppo/scheduler_logprob.py
```

## RL-100

- [项目](https://github.com/Lei-Kun/RL-100)、[论文](https://arxiv.org/abs/2510.14830)。
- 参考 `RL-100/rl_100/unidpg/uni_ppo.py` 中 compute_gae_per_env、transfer2online、
  dp_align_update_no_share，以及 `policy/rl100_2d.py` 的 all_step_action_logprob。
- 借鉴逐去噪转移 PPO、环境级 GAE 和独立在线 V 回归；通用 buffer、优化循环、
  LeTools DDPM 适配、ROS/Docker 多路采集在本模块实现。
- 不包含离线 IQL、动力学/OPE、IDQL、VIB/重建或 consistency distillation。
- 环境数量、原生 DDPM 去噪步数、采样预算和优化配置需要按目标任务验证；本版四路是
  工程上已验收的隔离规模，不声称与 RL-100 所有基准设置或训练收益严格等同。

实际参考源码文件的 SHA256 如下；内容指纹不替代上游 Git 提交身份：

```text
c8b84a8ec92c0fd65b5e31f9e0495bfeee00454b0bbe3e9d52502a1ccbb84a12  RL-100/rl_100/unidpg/uni_ppo.py
477d63d955d5fb2c5c978ca94aafcb240ff61890470f296ab8070fd1d11b793d  RL-100/rl_100/policy/rl100_2d.py
```

## 保留的扩展接口

`PolicyAdapter` / `PolicyCapabilities` / `PolicySample` 定义策略、概率项和导出能力；
`registry.py` 负责策略与目标的注册；`tasks/registry.py` 负责任务、部署合同和环境工厂。
这些公共接口保留以支持以后增加经过验收的策略或任务，本版注册项仅为 Diffusion、
在线 GAE/PPO 与 sim/icra_task1。

通用入口的未声明模式按 real 解析，仿真必须显式选择 sim；未注册的真机任务明确
拒绝，不复用模拟器生命周期、Docker 并行池或仿真成功信号作为真机实现。
默认真机依赖验收与真机在线训练是独立范围，前者不代表后者可用。

ACT/PAC-ACT 后训练实现与配置未包含在本版。LeRobot 的
[ACT 上游入口](https://github.com/huggingface/lerobot/tree/a07f22e22ce88cddff1f6eddced9ea008fbfc37c/src/lerobot/policies/act)
可作为后续扩展参考；链接不代表本版支持。SAC、IQL、真机在线任务和 EGL 也未启用。
新增实现应提供明确注册、概率合同、导出合同及相应验收，未知配置必须保持提前拒绝。

## 私有 ROS 构建依赖

锁定的 [ROS/Boost 来源](environment/ros_noetic/sources.lock.json) 和兼容补丁仅应用于
库外源码工作副本；不替换系统 ROS，不将第三方编译产物纳入此补丁。
具体 BSD/Apache/Boost 许可与署名见 [ROS 构建说明](environment/ros_noetic/README.md)。
