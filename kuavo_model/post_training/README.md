# Diffusion Policy 在线 GAE/PPO

本版在 LeTools 原生 Diffusion Policy 上进行在线 PPO 后训练，使用独立 V 网络和在线
GAE，导出可由原部署加载器读取的 `pretrained_model`。支持 task1 仿真中的单路、
两路与四路隔离采样。其他策略保留扩展接口，本版没有 ACT 实现或配置。

已完成原始 base 零更新导出、多路观测/控制与录像、短 PPO、完整状态恢复、原生部署
的功能链路验收；这不等于长训练稳定性或策略成功率保证。当前为隐藏 GLFW 窗口，
仍使用 X/GLX，尚无 EGL 后端。所有运行、测试、ROS 和编译命令在 Linux 执行。

**仿真 SDK 为 `1.2.2`；真机部署要求 SDK `1.3.3`，请使用独立环境。
本版仅注册仿真任务，没有实现或验证真机在线 PPO。**

通用配置未声明模式时默认 `real`，不会根据模板名、task 文件或部署类自动改成仿真。
默认真机任务当前会报未实现；只有 YAML 的 `environment.inference_env: sim` 或
CLI 的 `--inference-env sim` 明确选择仿真时，才允许使用仿真后端。

## 文件与依赖

本包和三个入口按仓库相对路径合入 LeTools；不覆盖原训练、部署或 flywheel 文件。
入口将本包作为顶层 `post_training` 导入，复用父仓库的 `kuavo_deploy` 和固定的
`third_party/lerobot`。运行输出应放在仓库外。

路径按实现范围区分：

| 范围 | 路径 |
|---|---|
| 通用模型/训练状态保存、加载、原子提交和保留 | `checkpoints/` |
| 通用环境接口、动作块执行与本地通信协议 | `environments/base_env.py`、`chunk_env.py`、`worker_protocol.py` |
| 仿真专属 ROS 生命周期、并行 worker、SDK 修正 | `environments/sim_*.py` |
| 原生仿真器创建/运行 | `environments/native_simulator.py`、`simulation_runtime.py` |
| 仿真并行采样 | `algorithms/ppo/sim_parallel_collector.py` |
| 仿真器自动重建和续训 | `sim_recovery.py` |
| 仿真固定清单评测 | `sim_evaluation_suite.py`、`sim_native_evaluation_worker.py` |
| ICRA Task1 仿真定义、后端、奖励 | `tasks/sim/icra_task1.yaml`、`environments/sim_icra_task1.py`、`rewards/sim_icra_task1.py` |

`tasks/registry.py`、`rewards/base_reward.py` 与 `reward_terms.py` 是公共注册/接口/基础项，
不代表所有任务使用 ICRA 奖励。`checkpoints/` 不启动 ROS 或 Docker，其通用保存逻辑
可供后续后端复用；当前真实功能验收范围仍为仿真，不宣称已验证真机训练。

- [环境与完整版本快照](environment/README.md)：Python 包、Conda、系统 ROS 和原生镜像分别说明。
- [ROS Python 3.12 构建](environment/ros_noetic/README.md)：私有 Boost.Python、cv_bridge、tf2_py、roslz4。
- [算法来源](UPSTREAM.md)：RL-100、LeTools 与 LeRobot 的来源及实现边界。

`requirements.txt` 是既有环境的增量依赖；`requirements-sim.txt` 是完整 Python
版本快照入口。它们用途不同。完整快照尚未进行干净环境重装，TorchCodec 版本差异
已在环境文档中标明，不更改正在运行的训练环境。

## 配置与模型预检

唯一公开示例为 `configs/post_training/icra_task1/diffusion_ppo.yaml`，明确用于
ICRA Task1 仿真、四路、500 更新。它不是通用入口的默认模式。
示例中的 `/path/to/...` 必须替换或通过 CLI 提供。相对配置值以 `--source-repo`
为基准；`--config` 参数自身按 shell 当前目录解析，包内任务资源按模块位置定位。
优先级为公共默认值 < 任务 YAML < 训练 YAML < CLI。

本仿真示例由 `environment.inference_env: sim` 与 `task_name: icra_task1` 显式选择。
任务 YAML 声明 4pro、双臂、rq2f85、joint、only_arm、16 维 state/action 等约束，
部署 YAML 仍沿用原 LeTools 的 simple/total 合并规则。模型维度、相机键、控制频率与
部署模式会交叉检查；真机或未知任务在模型加载/ROS 连接前拒绝，不回退到仿真。

```bash
cd /path/to/LeTools-Learning
python kuavo_model/train_post_training.py \
  --source-repo "$PWD" \
  --config configs/post_training/icra_task1/diffusion_ppo.yaml \
  --base-ckpt /path/to/base/pretrained_model \
  --deploy-config /path/to/validated_sim_deploy.yaml \
  --output-root /path/to/runtime/preflight --check-only

python kuavo_model/train_post_training.py \
  --source-repo "$PWD" \
  --config configs/post_training/icra_task1/diffusion_ppo.yaml \
  --base-ckpt /path/to/base/pretrained_model \
  --deploy-config /path/to/validated_sim_deploy.yaml \
  --output-root /path/to/runtime/zero_export --export-only
```

预检使用真实权重和合成观测检查处理器、动作块、独立 V 网络及行为概率重放。
零更新导出另核对参数结构、处理器文件及固定 RNG 下的原生动作 roundtrip。
两者都不连接 ROS 或更新参数，不能替代实际任务评测。

原生 base 目录必须有模型、配置和完整预处理/后处理文件。本版支持 RGB＋机器人状态、
原生随机 DDPM 和顺序动作队列；不支持 DDIM、flow、深度、额外 env-state、
PEFT 或 temporal ensemble。`n_action_steps: null` 保持基础策略执行长度。

## 两路与四路仿真隔离

`manage_post_training_simulators.py` 创建显式拥有的 Docker 实例。每路有独立网络
命名空间、ROS master、LCM 回环路由、ROS_HOME、评分、日志和可写工作区。
原生源码为只读下层，私有 OverlayFS 上层承接场景 XML、launch 和生成代码。
创建及 inspect 时核对原始 XML/launch 的 SHA256，不改写原始场景。

镜像须预先准备并验证，管理器不会自动拉取、构建或安装依赖。容器工作区路径必须与
镜像中二进制的构建路径匹配。创建前停掉会写入同一原始场景的旧启动器。
镜像、显示、GPU、CPU、端口、机器人版本和命令均由操作者在库外设置。

下面的变量需先按本机拓扑设置；四路用四组 `--cpus`，两路使用两组并采用独立目录。
每组至少三个 CPU，各组互斥，建议完整分配物理核及 SMT 线程，并为 learner 留出 CPU。

```bash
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

需要时显式传入 `--xauthority`，或成对的 `--robot-config-directory` 与
`--container-robot-config-directory`。机器人配置也采用私有可写上层。
创建命令输出 `runtime.json` 和 learner CPU 集合；学习进程及 RPC worker 应通过
`taskset` 绑定到保留的 learner CPU。

运行清单和 owner 记录明确包含 `inference_env: sim`；缺少该标记或标为 real 时，
并行池、恢复器和管理器均拒绝将其当作仿真实例。旧版未标注的 runtime 需要重新创建，
不能靠补一个路径或文件名把它隐式认作仿真。

只在 GPU 保留一份 actor/critic；普通用户 ROS worker 使用已激活的主机 Python/ROS
环境，通过 nsenter 进入相应网络命名空间。worker 的工作目录、SDK 相对日志路径和
ROS 日志分开。系统 `rosnode` 子命令不继承 learner 的整套 `sys.path`，连接 SDK 前
先预检 ROS CLI，避免跨 Python 版本标准库混用。

默认仅在私有 launch 中关闭原生 rosbag 录制，保留传感器与控制。额外 bag 需显式
`--record-native-rosbag`；它独立于三路 MP4。长训练应自行预算并清理运行产物，
管理器不清理其他容器、镜像或全局 Docker 缓存。

```bash
python kuavo_model/manage_post_training_simulators.py inspect \
  --runtime-root /path/to/runtime/simulators
python kuavo_model/manage_post_training_simulators.py stop \
  --runtime-root /path/to/runtime/simulators
```

stop 先验证整组完整 ID 与所有权标签，仅停止该组容器，保留日志及镜像。
同一终端需维持 Docker/nsenter 所需权限，程序不读密码或修改 sudoers。

## 从 base 开始 500 更新

`diffusion_ppo.yaml` 是 r1/e50/n10 四路模板：每个完整更新保存恢复点，保留最近
两个完整训练状态；第 50、100、…、500 更新固定保存可部署权重；训练后每个固定
权重评测 10 局。第一个 critic-only 预热包含在 500 个外层 update 中。

```bash
taskset -c "$LEARNER_CPUS" python -B -u kuavo_model/train_post_training.py \
  --source-repo "$PWD" \
  --config configs/post_training/icra_task1/diffusion_ppo.yaml \
  --base-ckpt /path/to/base/pretrained_model \
  --deploy-config /path/to/validated_sim_deploy.yaml \
  --parallel-runtime /path/to/runtime/simulators/runtime.json \
  --output-root /path/to/runtime/training
```

从原始监督学习 base 开始时不加 `--resume` 或 `--continue-from`。需要单路仿真时，
在库外复制该示例并设置 `environment.num_envs: 1`、
`parallel.runtime_manifest: null`，同时使用持续运行的外部 task1 仿真启动器；
一个 master 上只能有一个采集/评测进程占用任务服务。
两路改 `--num-envs 2` 并提供相应两路 runtime。512 是所有环境合计的物理步预算，
不是每路各 512，也不是一次更新只采 512 个 chunk。

训练完成后的 `Post-training result` 指向本次 attempt。checkpoint 的原始存储位于
首个实验目录；续训 attempt 通过链接共享它，不复制一套权重。
单纯完成训练不会自动启动固定清单评测；可按下节运行，自动恢复模式也可显式开启。

## 保存、恢复与评测

checkpoint 在原生导出、roundtrip 和完整状态写入通过后原子发布为数字目录。
`last`、`previous` 指向最近两次提交，故障中的 `.pending_*` 不作为恢复点。
完整状态包含 actor、critic、优化器、RNG 和计数；只用 `--base-ckpt` 加载权重不能
替代 `--resume`。固定评测 pin 可在恢复状态过期后继续保留原生权重。

```bash
taskset -c "$LEARNER_CPUS" python -B -u kuavo_model/train_post_training.py \
  --source-repo "$PWD" --config /path/to/runtime/train_config.yaml \
  --resume /path/to/experiment/checkpoints/last
```

续训必须使用对应实验的学习语义与评测协议。保存频率可在写锁内显式改变；其他学习
参数或计划改变应另起实验。`--continue-from` 只用于已完成阶段的独立后续阶段，
不是普通故障恢复命令。本版删除了未发布策略的配置字段，旧混合开发版本的 YAML
不能原样作为本版配置；请先在独立环境核对旧状态合同，勿覆盖正在训练的源码。

训练结束冻结 `evaluation_checkpoints.json`。在已准备好的原生单路 ROS namespace
中执行原部署脚本的评测套件：

```bash
python kuavo_model/eval_post_training.py \
  --source-repo "$PWD" --config /path/to/runtime/train_config.yaml \
  --inference-env sim \
  --checkpoint-manifest /path/to/experiment/evaluation_checkpoints.json
```

多路 Docker 使用各自 namespace，此命令必须连接其中一个已准备好的任务实例，不能
假定宿主机 master 与之相通。固定清单使用冻结的 single-env 原生部署协议；不是
`--num-envs 4` 交互评测。原生部署配置的 `inference.device` 要用 `cuda` 或 `cpu`，
训练的 `runtime.device` 可以用 `cuda:0`，二者不是同一个配置字段。

固定清单评测还要求 CLI 显式 `--inference-env sim`，并检查冻结部署配置中的
`inference_env: sim` 与 `real: false`；省略模式或明确选择 real 都不会调用仿真评测器。

evaluations 保存 `manifest_used.json`、`summary.json` 和每个权重的 attempt，含
结果、console log、部署配置、原生录像及可用时的评分快照。结果校验实际加载权重、
完整局数、进程返回值和诊断；正常跑完的零成功也属于有效评测。

## 三路录像

500 模板默认 `training.record_rollout_video: true`。其他入口可用
`--record-rollout-video`；已保存完整状态允许恢复后开启录像。
后台 FFmpeg（libx264）记录初始帧及每个实际控制步的原始 RGB，覆盖 chunk 内部动作，
每路独立视频目录，三相机 MP4 外附 `video.json`、`frames.jsonl` 和编码错误记录。
恒定播放帧率来自 control_hz，实际采集时间在 frames.jsonl。

有界队列不会因慢编码器阻塞控制；丢帧或收尾失败标记 `complete: false`。
故障 episode 保留可观察前缀并标记 `episode_failed`，视频完整不代表任务成功。
`source_checkpoint_update_index` 从模型元数据读取，原始 base 为 null；不能把独立
评测进程的 `policy_version: 0` 误读为所加载模型的训练轮次。

## 有界自动恢复

已有本版完整 scheduled checkpoint 时可在正常 `--resume` 上开启自动恢复，仅用于
两路/四路。它只处理采样阶段明确标记的观测过期或 generation 丢失；普通任务失败
保留为有效轨迹。配置、优化、概率、非有限动作、磁盘和权限错误不会自动重试。

```bash
taskset -c "$LEARNER_CPUS" python -B -u kuavo_model/train_post_training.py \
  --source-repo "$PWD" --config /path/to/runtime/train_config.yaml \
  --resume /path/to/experiment/checkpoints/last \
  --auto-recover \
  --simulator-create-command /path/to/runtime/simulator_create_command.json \
  --max-recoveries 20 --max-stalled-recoveries 3 \
  --recovery-min-free-gib "$MIN_FREE_GIB" --evaluate-after-training
```

JSON 保存操作者原创建命令的 argv 数组（也可在 argv/command 字段中）。程序只解析
create 参数，不执行 JSON 中的 shell/程序。启动时重建该组 runtime，故障时继续持有
checkpoint 写锁，关闭 worker、保存证据，核验所有权与来源后仅移除本组容器，旧目录
移至 `runtime_retired_*`，在同一路径创建新实例并刷新 namespace 清单。

然后恢复最新完整 actor/critic/优化器/RNG/计数，丢弃未提交采样，不重复预热。
同一恢复点连续失败 3 次停止，最多恢复 20 次；可配置磁盘余量。
人工中断、恢复失败或达到限制会退出。退出停止本组 native 实例，保留产物。
实际物理场景会重置，不能承诺跨故障轨迹逐位重现。
自动恢复不修复摔倒原因，也不证明策略收益；长运行仍须观察恢复频率和磁盘占用。
显式自动评测会先释放 learner，再在 env0 namespace 运行冻结套件；评测失败不重训。

## PPO 与环境语义

- V 网络从 actor 编码器拷贝后独立训练，不共享参数，没有 Q 网络或 IQL 优势。
- DDPM 保持原 `scheduler.step` 随机采样，不增加方差下限或替换为均值策略。
- 每个随机去噪转移使用相同在线 GAE，默认 `executed_chunk` 对计划执行片段求和；
  这是 RL-100 风格 surrogate，不是最终动作的边缘概率或所有 ratio 的乘积。
- 原生 batch=1 的 CNN/UNet 在概率重放时继续逐样本计算，再合并 minibatch loss，
  避免浮点内核差异放大小方差下的初始 ratio 误差。行为概率超容差即停止。
- chunk 奖励按物理步折扣，跨 chunk 用 gamma**实际步数，lambda 位于 chunk 决策尺度。
  成功 terminated 关闭 bootstrap；操作时限 truncated 用复位前末状态 bootstrap。
  GAE 不跨环境/episode 传播，actor advantage 标准化不改变 value target。
- 每个 PPO 批次只含同一策略版本，完成活动 episode 后更新。观测历史逐物理步维护，
  成功时停止剩余动作；ROS 故障丢弃未提交 rollout，不伪装成普通超时 transition。
- actor KL early-stop 会降低实际 actor 样本覆盖率；metrics 记录 optimizer steps、
  覆盖率、初始 log-ratio、梯度与 stop 位置。不能只凭外层 update 数推断学习量。

## 运行校验与验证范围

`--check-only` 检查模型、部署合同、独立价值网络与行为概率重放；`--export-only`
进一步检查原生导出结构与动作 roundtrip。`checkpoints/validator.py` 属于运行时校验，
在正常保存/导出流程中使用。

环境依赖与 ABI 可通过 `environment/install.sh --verify-only` 复核；仿真环境必须显式
加 `--simulation`。这些校验不替代实际 ROS 控制、隔离、录像解码、PPO 更新、完整
恢复和原生部署的功能验收。更换依赖、策略或后端后，应重新完成相应验证。
