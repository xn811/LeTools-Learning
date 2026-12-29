# 真机 ACT 后训练

## 1. 选择配置并启动

在仓库根目录执行。先填写 YAML 的路径和本机参数，再选择下列入口。所有相对路径从仓库根目录解析。

| 要做的事 | 配置文件 | 关键设置 |
| --- | --- | --- |
| 真机部署 | `configs/deploy/deploy_act_posttrain.yaml` | `record: false`，`zero_noise: true` |
| 零噪声采集 | 同上 | `record: true`，`zero_noise: true` |
| AR(1) 探索采集 | 同上 | `record: true`，`zero_noise: false` |
| 加噪运行且不记录 | 同上 | `record: false`，`zero_noise: false` |
| 短流程验证 | `configs/train/posttrain/act_sac.yaml` | `training.stage: smoke` |
| 仅预热 Critic | 同上 | `training.stage: warmup` |
| 预热后接一轮联合训练 | 同上 | `training.stage: full` |
| 从预热或上一轮开始新一轮 | 同上 | `training.stage: joint`，设置 `policy.initial_checkpoint` |
| 恢复中断的训练 | 同上 | 保留原阶段，设置 `training.resume`，清空 `policy.initial_checkpoint` |
| 离线生成 Critic 视频和曲线数据 | `configs/eval/critic_posttrain.yaml` | 填写 `checkpoint`、`base_checkpoint` 和待查看的记录 |

**真机部署与采集**

```bash
python kuavo_model/posttrain.py --config configs/deploy/deploy_act_posttrain.yaml
```

**离线训练**（所有阶段共用）

```bash
python kuavo_model/posttrain.py --config configs/train/posttrain/act_sac.yaml
```

**离线 Critic 可视化**

```bash
python kuavo_model/posttrain.py --config configs/eval/critic_posttrain.yaml
```

任一命令末尾追加 `--dry-run` 可检查配置和输入文件。训练和评测会检查所选记录的初始观测和每步动作后的观测，包括末帧，训练还会打印更新预算。检查期间不加载网络、不启动 ROS、不发送动作、不生成训练结果。检查通过后移除该参数执行。

入口按 YAML 顶层 `task` 分发，允许复制配置并另存为自定义文件名。部署和训练分别先读 [部署完整配置](configs/deploy/total/deploy_act_posttrain_total.yaml) 和 [训练完整配置](configs/train/posttrain/total/act_sac_total.yaml)，再按字段合并所选 YAML。同名列表整体替换。

## 2. 环境与适用范围

按 [LeTools 主文档](README.md) 准备训练或真机环境。使用 Python 3.11 及以上版本，初始化仓库对应的 LeRobot 子模块，安装额外依赖。

```bash
git submodule update --init --recursive
python -m pip install -r requirements_posttrain.txt
```

- 部署机需要 ROS、Kuavo SDK、相机和控制节点。先按设备的正常流程完成准备。训练和可视化可在独立机器上离线运行。
- 当前支持双臂关节控制、Qiangnao 连续抓握、头部与双腕 RGB 相机。输入状态和动作均为 16 维，顺序为左臂 7 关节、左手、右臂 7 关节、右手。关节单位为 rad，手部指令范围为 0～1。
- 使用完整 ACT `pretrained_model/`，保留模型、配置、两个处理器及其状态。按预处理器自动识别普通 ACT 与 masked ACT。后者在归一化前将 `observation.state[15]` 置零，记录中保留原始反馈。
- `device` 指当前进程可见的设备。例如执行 `CUDA_VISIBLE_DEVICES=1 python kuavo_model/posttrain.py --config configs/train/posttrain/act_sac.yaml` 时，YAML 设为 `cuda:0`。
- 仓库不包含模型、真机数据和特定任务的安全阈值。

## 3. 真机部署与逐步记录

编辑 [deploy_act_posttrain.yaml](configs/deploy/deploy_act_posttrain.yaml)。填写 `inference.pretrained_path`、`go_bag_path`、`task_prompt`、`device`，核对机器人型号、关节限位、图像尺寸和话题。默认同步推理 10 Hz，每局最多 200 个控制步。头部由外部控制。可选 `grasp_phase` 仅发布右手指令阶段，需设置 `topic` 和 `close_threshold`。

### 3.1 真机保护

将 `inference.safety_config` 指向本机已验证的配置，格式见 [safety_posttrain.yaml](configs/deploy/safety_posttrain.yaml)。两组数组各 14 个正数，依次为左臂 J1～J7、右臂 J1～J7，单位均为 rad。

| 字段 | 检查对象 |
| --- | --- |
| `startup_max_deviation` | 首个目标相对当前反馈允许的最大偏差，单个正数 |
| `joint_delta_limits` | 相邻下发指令的逐关节变化上限 |
| `tracking_error_limits` | 上次指令与实际反馈的逐关节偏差上限 |

缺失阈值或禁用保护会拒绝启动。首个目标通过检查后分步插值，各步继续检查关节范围、连续性和跟踪误差。部署、探索和回位均保留保护。启动前按设备操作规范核对工作空间、回位轨迹与急停条件。静态检查无法验证真实运动。

### 3.2 菜单

| 输入 | 操作 |
| --- | --- |
| `1` | 插值到 startbag 起点，再正放到工作位置 |
| `2` | 从当前位置执行 ACT，按 `record` 决定是否记录 |
| `3` | 松手，双臂 J1 各抬高 10°，保持偏移插值到工作位上方，恢复到 startbag 末帧 |
| `4` | 双臂 J1 各抬高 10°，回到 startbag 末帧，再倒放并插值回零 |
| `5` | 退出 |

抬手按当前双臂约定对 J1 各减 10°，更换机型前确认关节方向。startbag 仅用于工作位与回位轨迹。运行过程中输入 `p` 暂停或恢复，`s` 停止，`l` 查看日志，`h` 查看帮助，各按回车生效。

### 3.3 探索与标注

```yaml
post_train:
  record: false
  zero_noise: true
  dataset_root: /path/to/posttrain_dataset
  output_name: act_rollout
  exploration:
    ar1_rho: 0.95
    arm_std_rad: 0.01
    arm_max_abs_rad: 0.01
    gripper_std: 0.005
    gripper_max_abs: 0.01
```

每局重新初始化 AR(1)。每步在 ACT 队列取值或时序融合、反归一化之后，对当前物理目标加相关噪声，再经过部署检查。原始噪声按相关系数递推，输出按通道限幅。零噪声时实际标准差和限幅均为零。修改 YAML 后重启菜单。

开启记录时，选项 2 在环境重置后保存首次推理所用的观测。加载模型和等待节点的时间不产生 transition。每次完成下发并取得下一观测后写入一步。SDK 下发记录与实际关节反馈分别保存。首步插值过程不分拆为多个策略步。

手动停止、达到最大步数、安全截停或异常退出后进入人工标注。输入 `1` 成功、`2` 失败、`3` 无效，直接回车按无效处理。成功的末步奖励为 1，失败的末步奖励为 0，其余步为 0。安全截停、未完成控制步、异常退出或零步记录均不进入训练。仅完整的已记录步可用于排查。

## 4. 数据目录与分配

```text
<dataset_root>/
├── buffer/
│   ├── act_rollout_zero_noise/<episode_id>/
│   └── act_rollout_ar1_rho0.95_armstd0.01rad_gripstd0.005_armmax0.01rad_gripmax0.01/<episode_id>/
├── warmup/
├── round_001/
├── round_002/
└── expert/              # 可选，使用专家数据时手动创建
```

采集只写入 `buffer`，目录名由 `output_name` 与实际噪声设置生成。将选中的**整局目录**复制、移动或链接到各批次下，保留时间戳和随机后缀。每个批次下直接放各局，避免同一局重复入库。训练 YAML 中 `dataset.root` 与采集根目录对齐，批次路径相对该根目录。

建议将数据根目录设在 Git 仓库外。使用专家数据时，在数据根目录下手动创建 `expert/`，放入已转换的兼容记录，再将 `expert` 加到所需的训练批次列表中。程序不会自动录制或转换专家数据。

| 文件 | 用途 |
| --- | --- |
| `post_train.yaml` | 本局部署配置快照 |
| `metadata.json` | 权重与处理器指纹、状态布局、ACT 队列、控制频率、噪声和任务信息 |
| `observation_00000000.npz` | 第一次推理前的三路 RGB 与原始状态 |
| `step_XXXXXXXX.npz` | 动作均值、噪声、请求与下发动作、手部指令、时间、下一观测和计划上下文 |
| `capture.json` | 完成步数、停止原因和未完成命令 |
| `episode.json` | 人工标签、训练资格、末步和奖励 |

每次重规划保存归一化 action chunk，后续步保存队列偏移。支持任意合法的 `n_action_steps`，开启 temporal ensemble 时要求值为 1，并记录融合前的历史与计数。不同采集权重或探索参数可共用 replay，仍检查预处理、动作布局、限位、任务、采样频率及每局噪声记录的一致性。

## 5. 离线训练

在 [act_sac.yaml](configs/train/posttrain/act_sac.yaml) 中设置 `policy.base_checkpoint` 为原始 ACT 的 `pretrained_model/`。该参考策略保持冻结。配置示例：

```yaml
dataset:
  root: /path/to/posttrain_dataset
  warmup_dirs: [warmup]
  replay_dirs: [warmup, round_001]
  new_dirs: [round_001]
replay:
  actor_success_only: true
  sampling: uniform
  budget_source: all
  new_ratio: 0.5
```

- `smoke` 只读取 `warmup_dirs`，默认做 2 步 MC、4 步 TD(0)、1 步 Actor 和温度更新，再导出并重载验证。该输出用于检查链路。
- `warmup` 用完整轨迹从后往前计算折扣回报，仅更新双 Q Critic 与目标网络。默认 γ 为 0.99。
- `full` 先预热，再从预热结果启动一次 `joint`。只有一批数据时将 `replay_dirs` 也填成 `[warmup]`。
- `joint` 从 `policy.initial_checkpoint` 指向的阶段目录继续，读取 Critic、目标网络和优化器。若起点为已完成的联合轮次，也恢复 Actor、温度和优化器。要训下一轮，设置对应的批次目录，并将起点设为上一轮的 `round_001/` 等阶段目录。

### 5.1 采样与预算

| 设置 | 含义 |
| --- | --- |
| `uniform` | 从 `replay_dirs` 的所有有效控制步均匀采样 |
| `new_only` | 仅从 `new_dirs` 采样 |
| `mixed` | 按 `new_ratio` 从新旧两部分采样。`new_dirs` 必须包含在 `replay_dirs` 中 |
| `budget_source: all` | 按本阶段可采样总步数计算预算 |
| `budget_source: new` | 联合阶段只按新增步数计算预算，采样仍由 `sampling` 决定 |

默认 batch size 为 16，Critic 更新次数为 `floor(控制步数 × critic_utd)`，默认 UTD 为 0.25。联合训练每 `critic_steps_per_actor_step` 次 Critic 更新后更新一次 Actor 和温度，默认间隔为 4。例如 10,000 步有效数据对应 2,500 次 Critic 和 625 次 Actor 更新。

- Critic 按上表采样，成功局和失败局均可参与。下一步始终来自同一局。
- 默认 `replay.actor_success_only: true`。Actor、ACT Loss 和温度更新共用单独抽取的成功样本。在本轮 Replay 的所有成功局中按控制步均匀采样，包括即时奖励为 0 的中间步。`mixed` 的新旧比例仅用于 Critic。成功步数不足一个 batch 时有放回采样。没有成功局时可单独做 MC 预热，包含联合训练的任务会在更新前提示错误。
- 设为 `false` 时，Actor 与温度更新复用当次 Critic 的 batch。开关不改变更新预算。无效局不参与训练。

### 5.2 更新顺序

正式训练在构建 Replay 时检查记录结构、动作、终止信息及模型兼容性，按需读取和检查观测。未读到的坏帧可能不会暴露，需要全量检查时使用 `--dry-run`。MC 预热加载 Base ACT 用于预处理和初始化视觉骨干，跳过全量动作重推理和动作均值复现检查。

联合训练开始前，冻结的 Base ACT 为 ACT Loss 生成参考动作。默认开启 `replay.actor_success_only`，只重算成功局，关闭后重算本轮 Replay 的全部有效局。两种模式都保留原始动作队列或时序融合历史，Critic 的采样范围和更新预算不变。

日志 `BASE_REPLAY` 显示重推理范围、选中局数与步数、跳过步数和生成的计划数。动作均值复现检查只覆盖选中且采集权重与 Base 相同的局，数量见 `base_matched_episodes`。没有匹配局时显示 `max_abs_error n/a`，仍会生成参考动作。

1. Critic 输入当前三路图像、状态、实际下发动作和队列或融合上下文。预热目标为本局实际折扣回报。
2. 联合阶段采用单步 TD(0)。末步目标等于奖励。其余步用下一观测、记录的计划来源及偏移或融合历史，按当前 Actor 构造下一候选动作，使用目标双 Q 的较小值和相对熵修正计算目标。更新两路 Q 后软更新目标网络。
3. Actor 用计划来源观测重算动作均值，使用同一历史条件下的冻结 Base 均值作为 ACT 参考。训练采样的标准差和限幅在完整训练配置内单独设置，与真机采集 AR(1) 参数分开。
4. 优化 `actor_loss = sac_loss + act_loss_weight × act_loss`。ACT loss 对手臂和手部分别计算归一化均方偏差，各占一半。默认参考尺度为 0.25° 和 0.05，`act_loss_weight` 默认 1.0。这些尺度用于损失计算，不构成真机动作硬限位。随后更新温度。

### 5.3 保存和中断恢复

```text
<output_dir>/<job_name>_<时间戳>_<随机后缀>/
├── config.yaml
├── updates.jsonl
├── checkpoints/
│   ├── warmup/
│   ├── round_001/
│   │   ├── manifest.json
│   │   ├── training_state.pt
│   │   ├── pretrained_model/
│   │   ├── rollout.yaml
│   │   └── critic_review/   # 可选，启用自动评测后生成
│   ├── recovery/            # 可选，定期保存的中间恢复点
│   └── last
└── result.json
```

构建 Replay、全量检查观测和重算 Base 参考动作时分别显示进度。训练在启动或恢复后的第 1 步、每 `log_interval` 步（默认 100）及阶段末步打印本窗口平均损失和预计剩余时间。第 1 步单独统计，默认第 100 步显示第 2 至 100 步的均值。

每个阶段均保存最终 checkpoint。`training.save_interval` 按本阶段 Critic 更新次数计，默认 1,000,000。要只保存阶段最终结果，将它设为大于阶段预算的正整数。若训练中断且本阶段没有中间恢复点，需要从该阶段起点重新训练。`full` 已完成预热时可以从 `checkpoints/warmup` 启动 `joint`。

需要定期保存时可设为 500。`checkpoints/last` 指向最近完整写入的 checkpoint，训练期间可能指向中间恢复点。恢复时将 `training.resume` 设为对应恢复点路径，清空 `policy.initial_checkpoint`，保持训练设置和数据一致。旧版恢复点缺少成功采样开关，恢复旧训练时显式设置 `replay.actor_success_only: false` 并沿用旧更新比例。恢复到新输出目录，原目录保留。

联合阶段导出原生 ACT 并严格重载，复查前两局各至多两步。使用导出的 `rollout.yaml` 前补齐本机 startbag、保护配置与采集路径。仅预热不会导出新 Actor。旧版已完成的 MC 训练目录需要保留 `warmup_manifest.json`、`report.json`、`training_state.pt` 及联合轮次的 `pretrained_model/`，旧版未保存的动作限位等信息需要人工确认。

## 6. Critic 可视化

默认关闭自动评测。手动评测时优先将 `checkpoint` 填为训练结束时 `RESULT` 输出的最终阶段目录。预热选 `checkpoints/warmup`，联合训练选对应的 `checkpoints/round_001` 等目录。也可指定中间恢复点。需要检查泛化时，选择未加入训练的记录。

将训练 YAML 的 `evaluation.enabled` 设为 `true` 后，预热和联合训练各自在阶段完成时自动评测。按 `num_success` 和 `num_failure` 最多各取指定局数，默认各 5 局。数据不足时按实际数量生成。自动评测使用本阶段训练记录，只反映这些轨迹上的估值。正式评测对每个 checkpoint 只解码一次每步的当前观测，计算 Q 和生成视频共用图像，仅在保存视频时缓存当前一局的相机缩略图。

手动查看在 [critic_posttrain.yaml](configs/eval/critic_posttrain.yaml) 中填写：

```yaml
evaluation:
  checkpoint: /path/to/checkpoints/round_001
  base_checkpoint: /path/to/base/pretrained_model
  device: cuda:0
  output_dir: outputs/posttrain/critic
  episode_dirs:
    - /path/to/one_episode
  dataset_dirs: []
  save_video: true
  save_trace: true
```

`checkpoint` 可选预热或联合阶段目录。可列任意数量的单局目录，也可用 `dataset_dirs` 递归选择，避免重复。允许查看有完整控制步的 invalid 记录，奖励显示为 n/a。左侧显示头部和双腕画面，右侧按该局实际长度绘制 Q1、Q2、min(Q1, Q2)。顶部显示帧号、经过时间、奖励和结果。评测基于录制动作，不重新控制机器人。
