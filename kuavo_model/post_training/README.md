# Diffusion Policy 在线后训练

使用同一训练入口进行 Diffusion PPO 或冻结基座的 residual SAC 后训练。
ICRA Task1 采用四路隔离 Docker 仿真，GPU 上保留一份策略和价值网络，
ROS worker 通过独立网络命名空间连接各自仿真器。隐藏 GLFW 窗口依赖 X/GLX。

所有运行、编译和 ROS 命令在 Linux 执行。仿真环境使用
`kuavo-humanoid-sdk==1.2.2`，依赖与安装步骤见
[环境说明](environment/README.md) 和 [ROS Python 3.12 构建](environment/ros_noetic/README.md)。

## 文件结构

| 路径 | 职责 |
|---|---|
| `policies/diffusion/` | 原生 Diffusion Policy、处理器与 DDPM 转移概率 |
| `algorithms/ppo/` | 在线 GAE、独立 V 网络与 PPO 更新 |
| `algorithms/sac/` | twin Q、目标网络、温度、replay 与并行采集 |
| `residual/` | 冻结基座、残差网络、动作组合与序列化 |
| `common/` | 动作/观测接口、分布、部署队列与录像 |
| `checkpoints/` | 权重导出、完整训练状态、原子提交与保留策略 |
| `environments/sim_*.py` | ROS 生命周期、任务控制与隔离 worker |
| `environments/simulation_runtime.py` | 原生 Docker 仿真器管理 |
| `sim_recovery.py` | 仿真器重建、完整状态恢复与自动评测 |
| `sim_evaluation_suite.py` | 固定 checkpoint 的原生部署评测 |
| `tasks/sim/icra_task1.yaml` | 任务、环境及部署约束 |

三个入口位于 `kuavo_model/`：`train_post_training.py`、
`eval_post_training.py`、`manage_post_training_simulators.py`。
本包复用父仓库的 `kuavo_deploy` 与固定的 `third_party/lerobot`。

Residual 部署使用独立的 `kuavo_deploy/utils/policy_loader_residual.py`，
由 `script_auto_test_residual.py`、`sim_auto_test_residual.py` 接入原有控制和录像函数。

## 配置

公开配置位于 `configs/post_training/icra_task1/`：

| 配置 | 策略更新 | 采集/更新周期 | 固定权重 | 原生评测 |
|---|---|---|---|---|
| `diffusion_ppo.yaml` | 原生 DP + PPO | 500 | 每 50 周期 | 每份 10 局，训练后运行 |
| `diffusion_residual_sac.yaml` | 冻结 DP + residual SAC | 3 | 每周期 | 保存后 1 局，再继续训练 |

PPO 示例沿用基础 checkpoint 的动作块长度；residual SAC 示例执行 8 步动作块。
每次采集至少 512 个全局物理步，等待活动 episode 结束后更新。一个周期包含采集和学习；SAC 的梯度步数取决于新增 chunk transition
数量及 `updates_per_transition`，不等于外层周期数。

在库外复制所需配置并填入 `/path/to/...`。模型、部署 YAML、runtime 清单和输出
路径均由操作者提供。相对配置值以 `--source-repo` 为基准；`--config` 本身按
shell 当前目录解析。优先级为公共默认值 < 任务 YAML < 训练 YAML < CLI。

```yaml
policy:
  type: diffusion
rl:
  algorithm: sac
  residual_rl: true
environment:
  inference_env: sim
  task_name: icra_task1
  num_envs: 4
```

PPO 使用 `rl.algorithm: ppo`、`rl.advantage: gae`、
`rl.residual_rl: false`。任务显式选择 `inference_env: sim`；
通用入口省略模式时按 real 解析。任务和模型选择在加载权重及连接 ROS 前检查。

任务定义约束 4pro、双臂、rq2f85、joint、only_arm 和 16 维 state/action。
部署 YAML 沿用 LeTools simple/total 合并规则，并核对模型维度、相机键和控制频率。
基座目录应包含模型、配置及完整预处理/后处理文件，使用原生随机 DDPM 和顺序动作队列。

## 创建四路仿真

管理器使用预先准备的镜像与原生工作区。四路各自拥有网络命名空间、ROS master、
LCM 回环路由、ROS_HOME、评分和日志目录。原生源码为只读下层，私有 OverlayFS
上层承接 XML、launch 与生成文件。

按机器拓扑设置以下变量。四组 CPU 互斥，每组至少三个逻辑 CPU，并给 learner 和
ROS RPC worker 留出 CPU。镜像内二进制的构建路径必须与容器工作区路径一致。

```bash
cd /path/to/LeTools-Learning
python kuavo_model/manage_post_training_simulators.py create \
  --runtime-root /path/to/runtime/simulators \
  --image "$SIM_IMAGE" \
  --simulator-workspace /path/to/native_simulator_workspace \
  --container-workspace /path/to/container/workspace \
  --deploy-script src/data_challenge_simulator/examples/deploy/deploy.py \
  --robot-version "$ROBOT_VERSION" --master-port "$SIM_MASTER_PORT" \
  --cpus "$SIM_CPUS_0" --cpus "$SIM_CPUS_1" \
  --cpus "$SIM_CPUS_2" --cpus "$SIM_CPUS_3" \
  --gpu "$SIM_GPU" --display "$DISPLAY" \
  --x11-socket-directory /path/to/x11_socket_directory \
  --docker-command "$DOCKER_COMMAND" --namespace-command "$NAMESPACE_COMMAND"
```

需要 Xauthority 时传入 `--xauthority`。机器人配置目录使用成对的
`--robot-config-directory` 与 `--container-robot-config-directory`。
创建命令输出 `runtime.json` 与 `learner_cpu_ids`，训练进程用 `taskset`
绑定到保留的 learner CPU。

运行清单包含 `inference_env: sim`。读取缺少该标记的旧清单时，须由调用者显式
选择 sim；已有 real/null/未知标记不能覆盖。系统 ROS CLI 使用自己的 Python
搜索路径，避免继承 learner 的标准库路径。

原生 rosbag 默认关闭，三相机 MP4 由独立录像器记录。

```bash
python kuavo_model/manage_post_training_simulators.py inspect \
  --runtime-root /path/to/runtime/simulators
python kuavo_model/manage_post_training_simulators.py stop \
  --runtime-root /path/to/runtime/simulators
```

stop 在核对整组容器 ID 和所有权后停止该组，保留产物和镜像。
Docker/nsenter 权限由运行终端提供。

## 训练与恢复

将选择的 YAML 复制到 `/path/to/runtime/train_config.yaml` 并填写运行路径。
模型预检和零更新导出分别使用训练入口的 `--check-only`、`--export-only`；
两者不连接 ROS 或更新参数。

```bash
taskset -c "$LEARNER_CPUS" python -B -u kuavo_model/train_post_training.py \
  --source-repo "$PWD" \
  --config /path/to/runtime/train_config.yaml \
  --base-ckpt /path/to/diffusion/pretrained_model \
  --deploy-config /path/to/sim_deploy.yaml \
  --parallel-runtime /path/to/runtime/simulators/runtime.json \
  --output-root /path/to/runtime/training
```

从原始监督学习 base 开始时省略 `--resume` 和 `--continue-from`。
恢复已保存的完整学习状态：

```bash
taskset -c "$LEARNER_CPUS" python -B -u kuavo_model/train_post_training.py \
  --source-repo "$PWD" --config /path/to/runtime/train_config.yaml \
  --resume /path/to/experiment/checkpoints/last
```

checkpoint 完成部署加载与动作一致性校验、完整状态写入后，原子提交到数字目录。
`last`、`previous` 保留最近两份完整状态；固定评测点继续保留部署权重。
`.pending_*` 不作为恢复点。恢复使用相同的学习语义和评测协议；
`--continue-from` 用于已完成阶段的独立后续阶段。

PPO 状态包含 actor、critic、优化器、RNG 和计数。SAC 另保存目标 Q、温度及其
优化器、replay 索引、采样 RNG 与更新计数。RGB 帧按内容寻址存入 `replay/`，
仍被保留恢复点引用的帧不会在淘汰时删除。

首个训练目录存放 checkpoint，续训 attempt 通过链接共享它。完整续训需保留
checkpoint 所属实验的 `assets/` 和 `replay/`。

## 自动恢复与定点评测

自动恢复使用创建当前 runtime 的 JSON argv 数组。该文件由操作者保存在库外，
内容是上文 create 命令的完整参数数组，不是 shell 命令字符串。

```bash
taskset -c "$LEARNER_CPUS" python -B -u kuavo_model/train_post_training.py \
  --source-repo "$PWD" --config /path/to/runtime/train_config.yaml \
  --auto-recover \
  --simulator-create-command /path/to/runtime/simulator_create_command.json \
  --max-recoveries 20 --max-stalled-recoveries 3 \
  --recovery-min-free-gib "$MIN_FREE_GIB" --evaluate-after-training
```

续训时在该命令中添加 `--resume /path/to/experiment/checkpoints/last`。
恢复器只处理采集阶段明确标记的仿真观测、generation、SDK 控制连接和 reset/init
故障。它保存现场，核对所有权和来源后重建本组容器，恢复最新完整状态并丢弃
未提交采样。配置、优化、磁盘和权限错误直接退出。连续停在同一恢复点达到上限，
或人工中断时停止运行。

`evaluation.at_checkpoints: true` 在固定权重提交后关闭 rollout worker，
在 env0 namespace 运行部署评测，再创建新的 worker session 继续训练。
套件根据 checkpoint 格式选择原生入口或独立 residual 入口。
评测不进入 replay；失败时保留 checkpoint，恢复后先补该点评测。
PPO 配置关闭中途评测，可在训练后运行冻结清单：

```bash
python kuavo_model/eval_post_training.py \
  --source-repo "$PWD" --config /path/to/runtime/train_config.yaml \
  --inference-env sim \
  --checkpoint-manifest /path/to/experiment/evaluation_checkpoints.json
```

该命令连接已准备好的原生任务 namespace。自动恢复入口的
`--evaluate-after-training` 会进入 env0 namespace 完成相同套件。
结果写入 `evaluations/`，包含汇总 JSON/CSV、每点 console log、部署配置与录像。
同一权重和冻结协议的已有有效结果可复用。
训练的 `runtime.device` 可用 `cuda:0`；原生部署的 `inference.device` 使用
`cuda` 或 `cpu`，索引由子进程 GPU 可见性转换。

## Residual SAC 与部署

基座 DP 和残差特征编码器冻结，零均值初始化的残差网络使用 LayerNorm/Tanh MLP。
动作在原模型归一化坐标中组合：

`a = base_chunk + residual.scale * tanh(residual_latent)`

动作边界在组合阶段处理，随后只执行一次原生动作后处理。replay 保存实际采样的
base chunk；更新和下一次动作复用对应 context，不重新采样基座。
SAC 使用独立 twin Q、目标 Q 最小值、actor Q 均值和学习温度。
默认关闭 Q 目标的熵备份，熵定义在缩放前的单位残差坐标，目标为
`0.5 * 8 * 16 = 64`。物理步折扣为 `0.97**(1/8)`。

组合权重目录包含 `policy_bundle.json`、`actor.safetensors` 与元数据。
冻结 base 在实验 `assets/` 中保存一次，通过相对引用和内容指纹定位；
独立 residual 加载器识别组合权重，交由 `post_training` 中的组合策略维护
观测历史与动作队列。保存时的动作一致性校验使用同一 residual 加载入口。

手动部署评测使用已有部署 YAML，将 `inference.pretrained_path` 指向组合权重目录：

```bash
python -B -m kuavo_deploy.src.scripts.script_auto_test_residual \
  --task auto_test --config /path/to/residual_deploy.yaml
```

单独复制部署权重时，用 `checkpoints.bundle.materialize_bundle(source, destination)`
生成包含 base 的独立目录。它只导出推理所需文件；完整训练恢复仍使用原实验。

## PPO 与录像

PPO 保留原生 DDPM 随机转移，逐去噪转移使用在线 GAE，V 网络独立训练。
成功关闭 bootstrap，时限截断使用复位前末观测；GAE 不跨环境或 episode。
KL early-stop、actor 样本覆盖率、梯度和初始 log-ratio 记录在 `metrics.jsonl`。

两份配置均开启三相机 MP4。后台 FFmpeg 记录初始帧和每个完成控制步的原始 RGB，
附带 `video.json` 与 `frames.jsonl`。有界编码队列不阻塞控制，丢帧和收尾错误写入
完整性标记；故障 episode 保留可观察前缀。播放帧率来自 `control_hz`，实际时间
记录在 `frames.jsonl`。视频的 `source_checkpoint_update_index` 来自模型元数据。
