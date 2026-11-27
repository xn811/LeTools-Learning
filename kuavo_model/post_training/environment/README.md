# DP＋PPO 仿真环境

本版面向 Linux x86_64、Python 3.12、ROS Noetic 和原生 Docker 仿真器。
依赖分为 Python 包、Conda 二进制依赖、系统 ROS/编译依赖、原生仿真镜像四层。
一个 pip requirements 文件不能替代其余三层。

这里的 `requirements-sim*`、`environment-sim.yml`、`conda-sim.snapshot.txt` 和
源码版本记录明确属于仿真环境。通用安装器与验收器没有该隐含默认：未传
`--simulation` 时按真机依赖检查 SDK 1.3.3 与 KuavoRealEnv；显式传入该选项才使用
SDK 1.2.2 与 KuavoSimEnv。模式选择不会启动 ROS 节点、仿真器或机器人。

**SDK 版本：本版仿真使用 `kuavo-humanoid-sdk==1.2.2`；真机部署要求
`kuavo-humanoid-sdk==1.3.3`。请使用独立环境。本版没有实现或验证真机在线 PPO，
安装 SDK 1.3.3 不会启用真机训练。**

## 文件与版本来源

| 文件 | 作用 |
|---|---|
| `../requirements.txt` | 已有 LeTools 环境中的后训练增量依赖 |
| `../requirements-sim.txt` | 完整 Python 版本快照与本地可编辑源码的安装入口 |
| `../requirements-sim.lock.txt` | 实际环境的逐包精确版本，包含间接依赖 |
| `environment-sim.yml` | Python、pip、wheel、FFmpeg 和 PyAudio 的 Conda 引导配置 |
| `conda-sim.snapshot.txt` | 实际环境全部非 PyPI Conda 包的版本及 build 字符串 |
| `sim_source_revisions.json` | LeTools 父提交、LeRobot 提交、平台及 SDK 身份 |
| `ros_noetic/sources.lock.json` | 私有 ROS Python 3.12 组件的源码提交/归档校验 |

快照来自已运行环境的发行包元数据，未保留用户路径、私有 channel、editable URL
或 ROS 系统包注入路径。LeTools 和 LeRobot 通过源码安装，不把它们伪装为
`LeTools-Learning==0.1`、`lerobot==0.5.2` 的 PyPI 发布包。
`pip`、`wheel`、`PyAudio` 由 Conda 管理，不在 pip 清单中重复安装。
完整快照也包含父环境的通用工具；包在清单中不代表本模块会使用其云服务或其他策略。

这是一份完整的**已安装版本记录**，不是带下载地址与哈希的二进制锁。
Conda channel、wheel 来源/哈希、系统 apt 包版本和源码 dirty 状态未采集；
`environment-sim.yml` 重新解析间接依赖，不能宣称逐文件复制原环境。
完整版本快照尚未在全新 Linux 环境中重新安装验收。

### 已知待核验项

原环境记录 `torch==2.9.1`、`torchvision==0.24.1`、`torchcodec==0.10.0`。
PyTorch 官方给出的 2.9.1 配套 torchvision 为 0.24.1；但 TorchCodec 上游表中
0.10 对应 PyTorch 2.10，0.9/0.8 对应 PyTorch 2.9。
本版保留实测环境版本，没有静默降级或升级包。
ROS 图像采集和 FFmpeg MP4 验收不能替代 TorchCodec 数据集解码 ABI 验收。
正式将该快照标为“全新安装通过”之前，应在独立环境检查依赖解析和解码兼容性。
不要在正在训练的环境中为此更改包版本。

- [PyTorch 历史版本安装表](https://pytorch.org/get-started/previous-versions/)
- [TorchCodec 兼容表](https://github.com/meta-pytorch/torchcodec#compatibility-with-torch-versions)

## 完整快照的独立环境复核

以下命令在 Linux 执行，所有 `/path/to/...` 都应由操作者替换。
运行目录必须在仓库之外，并选择一个尚不存在的新前缀。
先检查 `sim_source_revisions.json` 与检出的父仓库和 LeRobot 是否一致：

```bash
cd /path/to/LeTools-Learning
git submodule update --init third_party/lerobot
git rev-parse HEAD
git -C third_party/lerobot rev-parse HEAD

conda env create \
  --prefix /path/to/new_runtime/envs/letools_post_training \
  --file kuavo_model/post_training/environment/environment-sim.yml
conda activate /path/to/new_runtime/envs/letools_post_training
```

先从官方 CUDA 12.8 wheel 源安装框架对，再从常规包源解析完整快照。
`--no-deps` 仅用于第一步选择框架 wheel；下一步正常解析全部依赖，不能省略。
快照中的 `==2.9.1` 允许官方 CUDA local-version 后缀，具体 wheel 身份仍需验收记录。

```bash
python -m pip install --no-deps \
  torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r kuavo_model/post_training/requirements-sim.txt
python -m pip check
```

不要将父仓库 `requirements.txt` 同时传入上面的 pip 事务：它要求 SDK 1.3.3，
与仿真快照的 SDK 1.2.2 冲突。本入口已包含父环境的实际 Python 包版本。
已有安装器的默认完整安装仍沿用父仓库依赖再显式覆盖仿真 SDK 的流程；
它没有自动改用本次版本快照，不应把两种流程混为“已锁定安装”。

依赖解析通过后，用已有安装器仅构建/验证私有 ROS 兼容组件：

```bash
bash kuavo_model/post_training/environment/install.sh \
  --source-repo "$PWD" \
  --runtime-root /path/to/new_runtime \
  --ros-only --simulation
conda deactivate
source /opt/ros/noetic/setup.bash
conda activate /path/to/new_runtime/envs/letools_post_training
```

编译、导入、CUDA、真实 checkpoint、三路录像及短 PPO/恢复验收分别完成后，
再将新环境用于长训练。`pip check` 不检查 C++/CUDA ABI，也不证明模型链路通过。
Conda 的完整观察清单保留了原始 build（包括 libpython 与解释器的不同补丁版本），
不自动将其改写成看似一致的新版本。

## 系统与原生仿真前置条件

- Ubuntu 20.04 / glibc 2.31 是已运行平台；其他 Linux 版本需要单独验收。
- 已安装 ROS Noetic、消息包、TF2 C++ 开发文件和 OpenCV 4。
- 编译工具：`git`、`cc`、`g++`、`make`、`pkg-config`、`binutils`；
  Ubuntu 开发包包括 `build-essential libopencv-dev libboost-regex-dev liblz4-dev`。
- 私有 Python 3.12 的 Boost.Python、cv_bridge、tf2_py、roslz4：
  见 [构建配方](ros_noetic/README.md)。不要把系统 Python 3.8 的二进制扩展当作
  Python 3.12 的 pip 包安装；系统 ROS 的纯 Python 包通过激活环境提供。
- 多路运行：Docker Engine、NVIDIA Container Toolkit、`nsenter`、`taskset`、
  OverlayFS、X11/GLX，以及创建所需命名空间和挂载的权限。
- 原生镜像必须已经构建好仿真工作区，并提供 `mount`、`ip`（iproute2）、
  `zsh`、`python3`；容器入口兼容 Python 3.8。宿主机 learner 使用独立 Python 3.12。
- 镜像、原生二进制、GPU 驱动和底层机器人配置不由 pip 清单创建。
  每次验收应在库外记录镜像 digest、原生源码提交、驱动和运行参数。
  镜像中的编译路径必须与容器工作区路径匹配。

本版不发布模型、数据集、容器镜像、私有编译产物、环境前缀、运行日志或具体主机设置。
