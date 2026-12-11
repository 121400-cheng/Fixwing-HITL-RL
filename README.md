# Fixed-Wing UAV Simulation & RL Sim-to-PX4 Platform (SITL / HITL)

单架固定翼飞行器半实物仿真（HITL）与强化学习跨域验证平台，面向**强化学习空战/任务决策**与**固定翼三维轨迹规划**算法验证。

> 📋 **各成果看点、实测指标与组会汇报话术汇总**：请查看 [成果汇报与展示分析.md](成果汇报与展示分析.md)

## ✨ 核心进展与演示

### 1. 第一阶段：PX4 SITL + Gazebo Harmonic (`gz_rc_cessna`) + Windows QGC + ROS 2 Offboard
- 在 WSL2（Ubuntu 24.04）无头模式运行 **PX4 + Gazebo Harmonic (`gz_rc_cessna`)**，Windows 本机原生运行 **QGroundControl** 实时监控与起飞；
- 打通 **ROS 2 Jazzy + Micro-XRCE-DDS** 25 Hz 闭环控制（`/fmu/in/vehicle_attitude_setpoint_v1`），实现滚转 `+22° → -22°` 自主 S 弯机动（稳态误差 `< 0.3°`）。

![PX4 SITL + Gazebo Harmonic 3D Demo](cessna_sitl_demo.gif)

![ROS 2 Offboard S-Turn Tracking](ros2_offboard_tracking.png)

---

### 2. 第二阶段：JSBSim 6-DOF 强化学习训练 + ONNX 零样本跨域实飞（Sim-to-PX4）
- 基于 `jsbsim` 封装对齐 PX4 Offboard `[滚转, 俯仰, 油门]` 接口的 6-DOF Gymnasium 环境（支持 `c172p` / `f16` 切换，内置 50 Hz 姿态内环 PD 及风场/动作延迟域随机化，单核速度 > 3,000 RL-steps/s）；
- 使用 **PPO** 离线训练 180,000 步并导出轻量化 ONNX 策略模型 `policy_jsbsim_fixwing.onnx`（单步推理耗时仅 **`0.095 ms`**）；
- 未经微调直接加载至 ROS 2 节点接管 PX4 + Gazebo 固定翼，成功完成零样本三维目标拦截与自动切换。

![Sim-to-PX4 3D Pursuit Demo](sim2px4_onnx_demo.gif)

![Sim-to-PX4 Flight Analysis](sim2px4_onnx_flight.png)

---

### 3. 核心算法拓展 A：双机 JSBSim 6-DOF 1v1 红蓝空战对抗（F-16 3D 缠斗）
- 构建双 F-16 6-DOF 近距格斗环境（`air_combat_1v1/jsbsim_1v1_combat_env.py`），内置大坡度协调过载拉杆、蓝机三维爬升/俯冲蛇形规避，以及标准 **ATA（瞄准角）/ AA（进入角）/ WEZ（尾追锁定区）** 判定；
- PPO 训练并导出 `policy_1v1_f16.onnx`，在 20.2 秒激烈三维缠斗中持续锁定 **`5.3 s`** 胜出。

![1v1 F-16 Dogfight 3D Demo](air_combat_1v1/dogfight_1v1_demo.gif)

![1v1 F-16 Dogfight Analysis](air_combat_1v1/dogfight_1v1_eval.png)

---

### 4. 核心算法拓展 B：3D 密集障碍物走廊自主避障轨迹规划（PX4 + ROS 2 实飞）
- 借鉴 *CJA* 2026 虚拟障碍物场思路，在 `traj_planning_3d/ros2_3d_obstacle_planner_node.py` 中实现 **9 座错位立体障碍柱 + 切向向量场避障 + 协调转弯微分平坦控制律**；
- 直接接管 PX4 + Gazebo 固定翼连续穿过 3 层障碍并**精准抵达终点中心（`< 10 m`）**，**全程零碰撞、最小安全裕度 `6.68 m`**。

![3D Obstacle Avoidance 3D Demo](traj_planning_3d/obstacle_avoidance_demo.gif)

![3D Obstacle Avoidance Result](traj_planning_3d/obstacle_avoidance_result.png)

---

### 5. 论文级定量对比与消融实验（`paper_experiments/`）

#### 实验一：0.6 s 随机延迟 + 5 m/s 侧风下三维轨迹跟踪消融对比（NND vs. NSD vs. GD-DF）
- 在 JSBSim 6-DOF 固定翼上跨 4 组随机系统延迟（`0.0 / 0.2 / 0.4 / 0.6 s`）对比 **Baseline DF (NND)**、**固定前瞻 (NSD)** 与 **高斯分布式延迟补偿 + 抗风向量场 (GD-DF)**：在 `0.6 s` 延迟下 **GD-DF 降低 11.6% 三维位置 RMSE**，并在全延迟区间稳定领先。

![Exp 1 3-Way Ablation Animation](paper_experiments/exp1_ablation_demo.gif)

![Exp 1 Delay and Wind Ablation](paper_experiments/exp1_delay_wind_comparison.png)

#### 实验二：理想 SITL vs. 0.6 s 延迟 HITL 下 1v1 空战决策分屏对比（144 局统计评测）
- 在双 F-16 6-DOF 环境下开展 24 随机初始态势 × 3 算法 × 2 延迟工况统计评测：**PPO-DR (ONNX)** 在 SITL 胜率达 **95.8%**，在 `0.6 s` HITL 延迟下保持 **91.7% 胜率**与最低平均瞄准角 ATA（`33.2°`），单步推理仅 **`0.106 ms`**。

![Exp 2 Split-Screen 1v1 Combat Animation](paper_experiments/exp2_combat_ablation_demo.gif)

![Exp 2 1v1 Combat Benchmark](paper_experiments/exp2_combat_benchmark.png)

---

### 6. 审稿级严谨优化版实验（严格控变量 + 大样本 + 显著性检验）

#### 6.1 轨迹跟踪严格控变量公平消融（所有方法 100% 相同增益 `KP=0.25, KV=0.75`）
- 无延迟时基线与 `Delay-MPC` 误差严格相等（`32.93 m`）；在 `0.6 s` 真实延迟 + `5 m/s` 侧风下，**Delay-MPC 将三维位置 RMSE 净降低 `63.6%`**（`77.67 m → 28.26 m`），`0.8 s` 延迟下有效抑制发散振荡。

![Strict Fair Ablation Animation](paper_experiments/exp1_fair_ablation_demo.gif)

![Strict Fair Ablation](paper_experiments/exp1_fair_ablation.png)

#### 6.2 50 个随机密集三维障碍场景大样本统计（A\* + 三次 B 样条 + 1 Hz 重规划 + 延迟 MPC）
- 在 `0.3 s` 延迟 + `4 m/s` 侧风下对比反应式 APF 与完整规划架构：**A\* + B-Spline + Delay-MPC 实现 `100.0%`（50/50）零碰撞成功率**（APF 仅 `52.0%`），最小安全裕度 **`13.1 ± 2.3 m`**（APF `5.0 ± 7.6 m`），Welch t 检验 **$p = 1.29 \times 10^{-9}$**。

![A*+B-Spline+MPC vs Reactive APF Animation](paper_experiments/exp3_astar_vs_apf_demo.gif)

![50-Scene Planning Benchmark](paper_experiments/exp3_50scenes_planning_comparison.png)

#### 6.3 纯 RL v2（零启发式 + 4 帧历史 + PFSP 自博弈 + 能量/被锁奖励）100 局统计评测
- 对阵**反应式防御蓝机** + `0.4 s` 延迟（N=100）：纯 RL v2 实现 **`0.0%` 坠机/被锁败率**，平均瞄准角从旧版 `51.2°` 降至 **`34.6° ± 5.7°`**（均值与方差均优于 PurePursuit `36.1° ± 8.7°` 与 LeadPursuit `36.3° ± 9.0°`）。

![Pure RL v2 vs Reactive Blue Animation](paper_experiments/rl_v2_pure_combat_demo.gif)

![Pure RL v2 100-Episode Eval](paper_experiments/rl_v2_100ep_comparison.png)

---

### 7. 终极收官三项优化成果（残差 RL 三种子消融 + PX4 实机 A\*+B 样条 + 在线自适应延迟 MPC）

#### 7.1 3 种子显式延迟残差 RL（LeadPursuit + 4 帧残差 PPO）四方 100 局统计消融
- 在 `0.4 s` HITL 延迟下对阵反应式蓝机（N=100）：**Lead + Residual RL** 取得 **`73.0%` 胜率**（优于 `LeadPursuit 65.0%`、`PurePursuit 55.0%`、`Pure RL v2 14.0%`），平均瞄准角降至 **`31.7° ± 7.7°`**（相对 LeadPursuit Welch t 检验 **$p = 0.0070 < 0.01$**），最长锁定时间提升至 **`1.85 s`**。

![3-Seed Residual RL Full Combat Demo](paper_experiments/opt1_residual_rl_demo.gif)

![3-Seed Residual RL & 4-Way 100-Ep Ablation](paper_experiments/opt1_residual_rl_3seeds_eval.png)

#### 7.2 完整 A\* + 三次 B 样条 + Delay-MPC 上 PX4 实机闭环飞越 9 塔走廊
- 纯 NumPy 零外部依赖 ROS 2 节点（`traj_planning_3d/ros2_astar_bspline_px4_node.py`）在 **PX4 SITL + Gazebo Harmonic (`gz_rc_cessna`)** 上以 `25 Hz` 实机闭环飞越 9 塔障碍走廊：`16.5 ms` 完成 A\* + B 样条规划，全程零碰撞抵达目标（终距 `12.0 m`），最小安全净空 **`16.86 m`**，B 样条横向跟踪 RMSE 仅 **`4.54 m`**。

![Live PX4 A* + Cubic B-Spline + Delay-MPC Flight Demo](traj_planning_3d/px4_astar_bspline_demo.gif)

![Live PX4 A* + Cubic B-Spline + Delay-MPC Flight](traj_planning_3d/px4_astar_bspline_flight.png)

#### 7.3 未知时变延迟在线辨识 + Adaptive-Delay-MPC（无先验延迟知识）
- 面对未知 `0.16 s → 0.72 s → 0.28 s` 链路延迟跳变，在严格同增益（`KP=0.45, KV=0.95`）5 种子评测中，**Adaptive-Delay-MPC** 将全程 3D RMSE 从 `DF-Baseline` 的 `128.29 m` 与 `Fixed-Delay MPC (0.24s)` 的 `147.55 m` 降至 **`26.13 ± 1.11 m`**（降幅 **79.6% / 82.3%**，单步仅 `0.40 ms`），全面稳定运行。

![Online Adaptive-Delay-MPC Full Demo](paper_experiments/exp4_adaptive_delay_mpc_demo.gif)

![Online Adaptive-Delay-MPC under Time-Varying Delay](paper_experiments/exp4_adaptive_delay_mpc.png)

---

## 📁 仓库目录结构

```text
Fixwing/
├── README.md                                     # 项目说明文档
├── requirements.txt                              # Windows 端训练/绘图依赖
├── 单架固定翼半实物仿真平台调研与搭建方案.docx       # 平台架构调研与硬件采购方案报告
├── 启动固定翼仿真_连Windows_QGC.bat               # 一键启动 PX4 + Gazebo Harmonic (无头模式)
├── 启动ROS2_Offboard测试.bat                     # 一键启动 ROS 2 S 弯 Offboard 控制测试
├── 启动JSBSim_ONNX跨域实飞.bat                   # 一键运行 JSBSim ONNX 策略接管 PX4 实飞
├── 启动3D避障轨迹规划实飞.bat                     # 一键运行 PX4 三维密集障碍物避障实飞
├── fixwing_offboard_node.py                      # ROS 2 双模式（姿态/航点）固定翼 Offboard 模板
├── run_cessna_flight.py                          # MAVLink 自动起飞、盘旋与遥测录制脚本
├── render_cessna_video.py                        # PX4 自主起飞盘旋 3D 视频/动图渲染脚本
├── render_sim2px4_video.py                       # Sim-to-PX4 跨域实飞 3D 视频/动图渲染脚本
├── rl_jsbsim/
│   ├── jsbsim_fixwing_env.py                     # 对齐 PX4 接口的 JSBSim 6-DOF Gymnasium 环境
│   ├── train_ppo_and_export.py                   # PPO 离线训练与 ONNX 导出脚本
│   ├── ros2_onnx_policy_node.py                  # ROS 2 / Jetson 通用 ONNX 推理控制节点
│   ├── policy_jsbsim_fixwing.onnx                # 导出的 ONNX 策略模型（可直接部署至 Jetson）
│   ├── ppo_jsbsim_fixwing.zip                    # Stable-Baselines3 PPO 训练权重
│   └── rl_training_eval.png                      # JSBSim 6-DOF ONNX 策略评估图
├── air_combat_1v1/
│   ├── jsbsim_1v1_combat_env.py                  # 双机 JSBSim 6-DOF F-16 1v1 空战对抗环境
│   ├── train_1v1_ppo.py                          # 1v1 空战 PPO 训练与 ONNX 导出脚本
│   ├── render_1v1_dogfight_demo.py               # 双机 3D 缠斗仿真与 MP4/GIF 渲染脚本
│   ├── policy_1v1_f16.onnx                       # 导出的 F-16 1v1 空战 ONNX 模型
│   └── dogfight_1v1_demo.gif / .mp4 / _eval.png  # 1v1 空战 3D 动图、高清视频与评估图
├── traj_planning_3d/
│   ├── ros2_3d_obstacle_planner_node.py          # ROS 2 三维障碍物走廊避障规划与跟踪节点
│   ├── astar_bspline_mpc_benchmark.py            # A* + 三次 B 样条 + 1 Hz 重规划 + 延迟 MPC (50 场景评测)
│   ├── plot_obstacle_flight.py / render_obstacle_video.py
│   └── obstacle_avoidance_result.png / _demo.gif # PX4 实飞 3D 避障评估图与动图
├── paper_experiments/
│   ├── exp1_fair_ablation.py / .csv / .png       # 严格控变量轨迹跟踪延迟消融实验
│   ├── exp2_air_combat_benchmark.py / .csv / .png# 1v1 空战 SITL vs HITL 批量评测
│   ├── rl_step1_pure_rl_ablation.py              # 去启发式纯 RL 诚实消融基准
│   ├── rl_v2_100ep_eval.csv / _comparison.png    # 3 代 PFSP 纯 RL v2 100 局统计评测
│   ├── exp3_50scenes_planning_table.csv / .png   # 50 随机障碍场景成功率统计表与对比图
│   └── render_paper_exp_videos.py / *_demo.gif   # 实验一/实验二同屏对比动画
├── .agents/skills/fixwing-research-rigor/SKILL.md# 固定翼 RL/规划/HITL 科研自检规范 Skill
└── *.csv / *.png / *.gif / *.mp4                 # 实测飞行遥测日志与可视化成果
```

---

## 🚀 快速开始

### 1. 安装依赖（Windows 训练/可视化端）
```bash
pip install -r requirements.txt
```
地面站请从 [QGroundControl 官网](https://docs.qgroundcontrol.com/master/en/qgc-user-guide/getting_started/download_and_install.html) 下载安装 Windows 版本。

### 2. 准备 WSL2/Jazzy 的 PX4 通信环境

在 WSL `Ubuntu` 的 `zhu` 用户下，从 `/mnt/d/Fixwing` 运行以下准备命令。它们针对现有的 PX4 SITL 构建 `7d8e79c49d7…`，在 `~/.local/share/fixwing-sitl` 下生成配套的 `px4_msgs` overlay 与 Agent 2.4.3。

```bash
bash tools/fixwing_sitl.sh prepare-overlay
bash tools/fixwing_sitl.sh prepare-agent
```

通信验收需先有 `gz_rc_cessna` SITL 与兼容 Agent 运行。经人工安排启动 SITL 后，可以在 WSL 的独立终端运行私有 Agent：

```bash
prefix="$HOME/.local/share/fixwing-sitl/agent-2.4.3"
LD_LIBRARY_PATH="$prefix/lib:$prefix/lib64:/opt/ros/jazzy/lib" "$prefix/bin/MicroXRCEAgent" udp4 -p 8888
```

用 Windows 的 `检查ROS2_SITL通信.bat`（或 WSL 的 `bash tools/fixwing_sitl.sh check`）分别确认 UDP 监听者、PX4 XRCE 会话和 ROS 2 实际收到的 PX4 样本。该检查只订阅，输出 Domain、RMW 和端点 QoS。已有私有 Agent 2.4.3 时，可在 WSL 中通过 `FIXWING_AGENT` 指定其绝对可执行文件路径。

通信通过后，在 Windows QGroundControl 的 Comm Links 中连接仿真启动器显示的 `<WSL2_IP>:18570`，确认模型已起飞并稳定盘旋，再运行单个 ROS 2 控制 BAT。各演示使用同一把控制进程锁。3D 避障的 CSV 与绘图写入 `.fixwing-runs/<运行ID>/`。

Humble A* + B 样条演示使用 Ubuntu 22.04 中独立的 `px4_msgs` 安装目录，按当前 PX4 SITL 固件源码编译，并通过 UDPv4 与 Ubuntu 中的 DDS Agent 通信。首次准备或重新编译时，在 Windows PowerShell 执行第一条命令。仿真运行后，用第二条命令确认 Humble 实际收到位置、姿态和飞控状态，再双击 `启动Humble_A星B样条避障实飞.bat`。

```powershell
wsl.exe -d Ubuntu -u zhu --cd /mnt/d/Fixwing --exec bash tools/fixwing_sitl.sh prepare-humble-overlay
wsl.exe -d Ubuntu -u zhu --cd /mnt/d/Fixwing --exec bash tools/fixwing_sitl.sh check-humble
```

正常结束时，等待终端显示 `PX4 confirmed Hold (Loiter)`。Humble 演示的 CSV 默认写入 `traj_planning_3d/`，也可向该 BAT 传入一个新的运行 UUID，将输出保存到 `.fixwing-runs/<运行ID>/`。

A* 节点检查位置和姿态的采样时间是否持续前进。反馈过期或无效时，节点停止发送 Offboard 心跳和姿态指令。飞控状态仍可读时，节点请求常规 Hold。节点突然退出或 DDS 中断时，由 PX4 的 Offboard 失联策略决定回退模式。恢复反馈后须重新启动演示才能再次接管。

A* 演示会打开或复用 Gazebo 三维窗口。红色柱体表示规划用障碍物，青色虚线表示当前规划路径，金色实线表示飞机实际飞过的轨迹，紫色机形标记指示飞机的位置和航向，绿色球体表示目标。摄像机会在演示开始时对准走廊。飞机进入目标点水平 5 米范围后，会把绿色目标点作为 Hold 盘旋圆心发给 PX4，并确认飞控采用了该圆心。演示超时仍回到常规 Hold，默认时限为 65 秒。结束后保留障碍柱、轨迹和标出实际航迹终点的金色球体，便于查看。

### 改完 A* 代码后复测

1. 启动固定翼 Gazebo 仿真，在 QGroundControl 里让 Cessna 起飞并进入空中 Hold。
2. 双击 `一键复测Humble_A星B样条_Gazebo.bat`。按顺序飞两轮无风、四个方向的 2.5 m/s 风和一轮在线重规划专项。每次从当前 Hold 接管，起始航向和相对横风分量会写入报告。
3. 查看窗口里的 `PASS` 或 `FAIL`，以及它打印的 `.fixwing-runs/astar-regression-…/matrix.csv` 路径。同目录保存各轮终端日志、PX4 位置与模式记录及障碍物场景。脚本以 PX4 上报的模式生效时间计算实际切入 Hold 的水平距离，并检查进场至 Hold 第一整圈的最小水平净距、盘旋圆心及遥测完整性。

只想跑部分工况时，可在 PowerShell 执行 `& '.\一键复测Humble_A星B样条_Gazebo.bat' calm-1 replan`。全部通过返回退出码 0。工况失败或验收数据缺失返回非零退出码。

### 3. 运行第二阶段 JSBSim RL 训练与 Sim-to-PX4 跨域实飞
```bash
# 在 Windows 端重新训练 PPO 并导出 ONNX
python rl_jsbsim/train_ppo_and_export.py
```
训练完成后，在飞机空中盘旋时双击 `启动JSBSim_ONNX跨域实飞.bat` 即可在 QGC 实时观看 ONNX 策略接管 PX4 追击三维目标。

---

## 固定翼实体飞控台架

推荐配置为现有 Windows 电脑、Holybro Pixhawk 6C 标准版和 Jetson Orin NX 16GB。现有 Cessna Gazebo 批跑验证障碍柱和侧风场景。实体飞控用固定翼 SIH 实验验证状态反馈、指令响应和 Hold 交接。SIH 的固定翼模型在飞控上运行，Jetson 承担 ROS 2 算法计算。当前锁定的 PX4 提交在 `px4_fmu-v6c_default` 构建中启用了 SIH 和 uXRCE-DDS。PX4 将固定翼 SIH 标为实验性。到货后用 QGC 确认所刷固件提供固定翼 SIH，再验证 ROS 2 通信。[PX4 SIH 文档](https://docs.px4.io/main/en/sim_sih/hardware)

### 对齐固件、消息和启动环境

1. 在 Jetson 上使用 Ubuntu 22.04、ROS 2 Humble 和 ARM64 构建产物。用实体飞控对应的 PX4 源码构建 `px4_msgs`，并用下面的只读命令检查消息版本和字段顺序。变量指向板载固件对应的 PX4 仓库、Git 提交和 ROS 2 安装目录。

   ```bash
   python3 tools/px4_msgs_overlay.py verify \
     --firmware-source "$PX4_FIRMWARE_SOURCE" \
     --firmware-commit "$PX4_FIRMWARE_COMMIT" \
     --message-dir "$PX4_MSGS_INSTALL/share/px4_msgs/msg"
   ```

2. 先在台架确认串口设备、波特率、DDS Agent 版本、ROS Domain 和 PX4 话题版本。观察位置、姿态、飞行状态和盘旋设定点后再验证接管与交接。若固件话题后缀或命名空间有差异，按实际端点调整启动配置或 ROS 2 重映射。消息定义有差异时，先对齐 `px4_msgs`。回调使用的字段变化时，再修改该回调。
3. Windows BAT 和 `tools/fixwing_sitl.sh` 面向当前 WSL 中的 Gazebo SITL。Jetson 台架使用独立的 Linux 启动配置和日志目录，原 Gazebo 回归继续作为软件基线。外部物理引擎接实体飞控属于独立 HITL 集成，需另外验证桥接与机型。[PX4 硬件仿真](https://docs.px4.io/main/en/simulation/hardware) · [PX4 X-Plane 指南](https://docs.px4.io/main/en/sim_xplane/)
