# Linux 环境安装与 ROS Noetic 兼容构建

本入口构建独立的 Python 3.12 ROS 兼容组件，不克隆其他人的环境。
已有安装器默认解析原 LeTools 依赖和 DP 后训练增量；只有显式 `--simulation`
才在之后设置仿真 SDK 1.2.2。完整版本快照的独立安装流程见
[环境清单](../README.md)，它不与父 requirements 在同一次 pip 事务中安装。

**SDK：仿真使用 `1.2.2`，真机部署要求 `1.3.3`。本版只支持仿真在线 PPO。**

安装/验收入口未传 `--simulation` 时默认真机依赖模式：要求 SDK 1.3.3，
导入 KuavoRealEnv，不导入 KuavoSimEnv。显式仿真模式要求 SDK 1.2.2 并导入
KuavoSimEnv。两种模式都只构建和检查依赖，不构造环境对象、不执行机器人动作，
也不证明真机在线训练已实现或验证。

Ubuntu 20.04 系统 ROS 扩展面向 Python 3.8，固定 LeRobot 则使用 Python 3.12 / NumPy 2。
此配方私有构建 Boost.Python、cv_bridge、tf2_py、roslz4，保留系统 ROS 的原组件。
私有组件已用于 Linux 模型/ROS/仿真功能链路；每个新环境仍必须重新验收动态链接、
图像、TF、压缩与 rosbag API，再做实际模型和控制验证。编译成功或依赖解析成功
不代表完整链路通过；本次完整依赖快照尚未在干净环境重装。

## 前置条件与范围

- Linux x86_64、NVIDIA GPU 和可用驱动、Conda/Miniforge。
- 已安装的 ROS Noetic，默认 `/opt/ros/noetic`。
- 系统构建工具 `git`、`g++`、`make`、`pkg-config`、`binutils`，以及
  系统 tf2 的头文件、动态库及 pkg-config 文件，OpenCV 4、Boost 开发头文件和对应的 Boost.Regex 动态库。Ubuntu 20.04 对应
  `build-essential pkg-config binutils libopencv-dev libboost-regex-dev liblz4-dev`。
- 原仓库及其固定 LeRobot 子模块已检出；本模块运行时不导入 RL-100：

~~~bash
git submodule update --init third_party/lerobot
~~~

安装器检查这些前置条件，不执行 sudo，不安装系统 ROS，也不修改系统 cv_bridge、
用户 `.bashrc`、全局 pip 配置或原仓库文件。系统依赖缺失时先报告缺失项。
Linux 默认安装沿用原 requirements 的 SDK 1.3.3；`--ros-only` 保留现有 SDK，
验收时仍按所选模式检查版本，版本不符则报错。只有显式 `--simulation` 才应用
SDK 1.2.2。本工具不启动 ROS master、仿真或机器人进程。

## 默认真机依赖环境

在原仓库根目录执行，用仓库外的绝对路径替换运行目录：

~~~bash
bash kuavo_model/post_training/environment/install.sh \
  --source-repo "$PWD" \
  --runtime-root /path/to/rl_post_training
~~~

## 显式仿真依赖环境

本版 DP＋PPO 仿真复现必须加 `--simulation`：

~~~bash
bash kuavo_model/post_training/environment/install.sh \
  --source-repo "$PWD" \
  --runtime-root /path/to/rl_post_training \
  --simulation
~~~

执行顺序：

1. 创建 `<runtime-root>/envs/letools_post_training`，Python 3.12。
2. 安装原安装脚本中的 ffmpeg 6.1.1、pyaudio；解析原 requirements、
   固定 LeRobot 的 training/dataset/diffusion 扩展、pyarrow 21.0.0 和后训练 requirements。
3. 仅 `--simulation` 时，在原依赖安装之后设置 SDK 1.2.2。
4. 构建私有 Boost.Python、cv_bridge、tf2_py 和 roslz4，执行验收。
5. 成功后在该 Conda 环境内写入局部激活/退出钩子，并保存新的依赖快照。

已有环境会拒绝默认重复安装。中断后可显式用 `--resume-install` 继续完整安装；
只修复 ROS 兼容性用下面的 `--ros-only`，避免重新解析整套模型依赖。

## 当前环境仅修复 ROS

~~~bash
bash kuavo_model/post_training/environment/install.sh \
  --source-repo "$PWD" \
  --runtime-root /path/to/rl_post_training \
  --ros-only --simulation
~~~

这个模式复用指定运行目录中的现有环境，不克隆、不重建环境；
只应用显式指定的仿真 SDK 设置，检查依赖，然后构建和验证 ROS 兼容组件。
`--jobs N` 控制编译并行度，默认 4。`--ros-prefix PATH` 可指定 Noetic 前缀。

## 构建的技术边界

- `sources.lock.json` 固定 Boost 1.85.0 官方归档 SHA256，以及
  vision_opencv 1.16.2 的完整提交 `08b012c038e575d7fe1d538f11235a994159dc93`。
  TF2 Python 绑定来自 geometry2 0.7.10，完整提交
  `40ce3df158c80cc4ac5edc5b1c22fe833d0cbc4c`；安装器先核对系统 tf2
  的 pkg-config 版本与该源码版本一致，版本不符时停止并报告。
  ROS LZ4 源码来自 ros_comm 1.17.4，完整提交
  `25d371664e34ec9d26ee331434de9a38c412c890`，编译原生 C 编解码器和 Python 绑定，
  对接系统 liblz4，不依赖系统 Python 3.8 的 roslz4 扩展。
  这些是本次修复选择的固定输入，实际构建成功仍需验收。
- Boost 只构建 `boost_python` 目标，针对当前 Python 3.12；不构建 Boost.NumPy。
- 独立 CMake 工程编译锁定的原生 cv_bridge 源码，保留 `cv_bridge.CvBridge` API。
  使用系统 ROS 消息头文件和 OpenCV C++ 4.x，不重建整个 ROS 工作区。
- 同一 CMake 工程编译原生 tf2_py C API 绑定，保留 BufferCore 和原生异常类。
  复用系统 tf2 C++ 核心，通过 `Python3::Module` 对接当前解释器。
  私有安装前缀保留目录名 `cv_bridge/`，其 site-packages 同时包含 cv_bridge、tf2_py、roslz4；
  激活钩子将它们一起提供给原生 SDK/LeTools 导入路径。
- roslz4 使用锁定源码中的完整流式压缩实现及 Python 包，保留 ROS LZ4 格式与原生 API；
  按上游结构分别构建私有 `libletools_roslz4.so` 和 Python `_roslz4.so`，
  避免头文件常量在同一共享对象中重复定义，Python 扩展用相对 RPATH 加载私有内核。
  实际验收覆盖分段压缩/解压，以及原生 rosbag 的 LZ4 文件写入、读回。
  临时文件只在仓库外的构建目录中创建并清理，不启动 ROS 节点或仿真。
- 使用当前解释器的 NumPy 头文件和 CMake `Development.Module`，
  不把 `sysconfig.LDLIBRARY` 的 `libpython3.12.a` 嵌入扩展。
- `patches.json` 明确列出 NumPy 初始化错误传播、NumPy 2 字节序 API 及
  `tobytes` 修改；仅修改运行目录中的源码工作副本，并严格检查匹配次数。
- 私有 C++ 库命名为 `libletools_cv_bridge.so`，动态链接路径指定私有 Boost
  和 ROS 库，系统 `libcv_bridge.so` 保留。C++ 库显式链接与系统 Boost 头文件
  版本一致的 Regex 动态库；Python 模块使用另行构建的 Python 3.12 Boost.Python。
  C++ 库在链接阶段禁止未解析符号，验收时另外执行 `ldd -r` 检查。
- 按解释器、NumPy、编译器、系统 OpenCV、ROS 路径和构建配方哈希划分缓存。
  重复执行会复用同一构建，但仍重新验收。配方或相关环境改变时生成新的构建目录。
- Boost.Python 有单独的组件缓存，ROS 构建配方或验收器变化无需因此重编 Boost。
  缓存核对 Python/编译器身份、固定 Boost 来源、构建函数和二进制 SHA256。
  对缓存功能引入前的产物，只迁移本工具指定旧版本构建器、相同解释器/编译器和
  完全匹配的 Boost.Build 配置生成的库。没有匹配缓存时仍从官方固定源码编译。
  缓存路径和迁移来源只记录在仓库外，不写入公开的主机配置。

来源：

- [vision_opencv 1.16.2](https://github.com/ros-perception/vision_opencv/tree/08b012c038e575d7fe1d538f11235a994159dc93)
- [geometry2 0.7.10](https://github.com/ros/geometry2/tree/40ce3df158c80cc4ac5edc5b1c22fe833d0cbc4c)
- [ros_comm 1.17.4](https://github.com/ros/ros_comm/tree/25d371664e34ec9d26ee331434de9a38c412c890)
- [Boost 1.85.0 官方下载校验](https://archives.boost.io/release/1.85.0/source/boost_1_85_0.tar.bz2.json)
- [Boost.Python 构建配置](https://www.boost.org/doc/libs/1_85_0/libs/python/doc/html/building/configuring_boost_build.html)
- [NumPy 2 迁移指南](https://numpy.org/doc/2.0/numpy_2_0_migration_guide.html)

上游 cv_bridge 源文件保留其原始 BSD / Apache 2.0 署名与许可证文本；
下载的完整上游源码及本地修改均保存在运行目录中。geometry2、ros_comm 和 Boost
保留各自原项目许可证及署名，安装产物附带相应源码/许可声明。

## 验收、加载和记录

验收器先检查扩展的动态依赖，再用两个独立子进程分别以
“先加载 PyTorch”和“先加载 CvBridge”的顺序验证：

- cv_bridge 导入路径命中私有安装前缀，且没有 Python 3.8 / Boost.Python 3.8 链接。
- 私有 CvBridge C++ 库和 ROS LZ4 C 内核的动态符号完整，Python 包装加载的是对应私有库。
- tf2_py 导入路径命中同一私有前缀，离线 BufferCore 的变换写入、查询及异常行为正确；
  这不创建 ROS 节点，也不需要 ROS master。
- roslz4 导入路径命中同一私有前缀，原生流式压缩往返和 LZ4 rosbag 文件读写正确。
- 原始图像往返、BGR/RGB 转换、PNG 压缩往返、大端 mono16 转换。
- CUDA 前向/反向、torchvision、SDK、ROS 消息，以及按模式选择的原生环境类导入：
  默认真机 KuavoRealEnv / SDK 1.3.3，显式仿真 KuavoSimEnv / SDK 1.2.2。
- 原生 Diffusion 类和后训练适配器、PPO 模块导入。
- 进程没有创建 ROS 节点，`pip check` 通过。

子进程崩溃或超时会使验收失败并留下报告；只有全部通过才写 `ready.json`
和 `env_records/ros_noetic_current.json`，其中记录明确的 inference_env 与验收范围。
这不代表真实模型、仿真任务或真机控制已经通过验证。

安装脚本是子进程，不会修改当前终端的环境。成功后，按下面顺序加载：

~~~bash
source /opt/ros/noetic/setup.bash
conda activate /path/to/rl_post_training/envs/letools_post_training
~~~

已激活该环境时，先 `conda deactivate`，再按上述顺序重新激活。
钩子只设置私有 cv_bridge 的 Python 搜索路径，并在退出时恢复先前的 PYTHONPATH；
NumPy 版本发生变化时拒绝加载旧构建。之后仍需按原方式配置具体 ROS 工作区。
本工具不生成整体后训练的一键 source 或仿真启动 pipeline。

仅重新验收，不安装依赖或重新编译：

~~~bash
bash kuavo_model/post_training/environment/install.sh \
  --source-repo "$PWD" \
  --runtime-root /path/to/rl_post_training \
  --verify-only --simulation
~~~

运行目录结构：

~~~text
<runtime-root>/
├── envs/letools_post_training/
├── dependencies/
│   ├── downloads/                  # 校验过的下载归档
│   ├── boost_python/<key>/         # 与 ROS 配方分开的组件缓存
│   └── ros_noetic/<recipe-key>/
│       ├── inputs.json
│       ├── sources/                # 固定上游源码
│       ├── cv_bridge_work/         # 应用补丁的独立副本
│       ├── build/
│       ├── boost/lib/
│       ├── cv_bridge/              # cv_bridge、tf2_py、roslz4 私有前缀
│       ├── verification.json
│       └── ready.json              # 仅验收成功后产生
├── logs/install_environment_<stamp>.log
└── env_records/
    ├── ros_noetic_current.json
    └── environment_<stamp>/        # 成功后的新快照，保留之前的记录
~~~

运行目录中的绝对路径、源码下载、构建产物、钩子和报告不放入 GitHub。
仓库中只保留通用安装器、构建配方、来源锁、兼容修改和说明。
