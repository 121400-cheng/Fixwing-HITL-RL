# Fixed-Wing UAV Simulation & RL Sim-to-PX4 Platform (SITL / HITL)

单架固定翼飞行器半实物仿真（HITL）与强化学习跨域验证平台，面向**强化学习空战/任务决策**与**固定翼三维轨迹规划**算法验证。

> 📋 **各成果看点、实测指标与组会汇报话术汇总**：请查看 [成果汇报与展示分析.md](成果汇报与展示分析.md)
>
> ⚠️ **2026-12-11 代码修订（见 [代码分析报告.md](代码分析报告.md)）**：训练/部署观测统一、实验去混杂、统计方法修正。标注 **【待重跑】** 的数字来自修订前的代码，不能再引用；按 [RERUN_CHECKLIST.md](RERUN_CHECKLIST.md) 重跑后替换。各图/动图同理，在重跑前仍是旧版本。2026-12-11 已重跑并更新：第 2 阶段单机 RL、6.1、6.2、7.2、7.3（含对应图和动图）。实验二、6.3、7.1（空战、PFSP、残差 RL）尚未重跑，仍为【待重跑】。

## ✨ 核心进展与演示

### 1. 第一阶段：PX4 SITL + Gazebo Harmonic (`gz_rc_cessna`) + Windows QGC + ROS 2 Offboard
- 在 WSL2（Ubuntu 24.04）无头模式运行 **PX4 + Gazebo Harmonic (`gz_rc_cessna`)**，Windows 本机原生运行 **QGroundControl** 实时监控与起飞；
- 打通 **ROS 2 Jazzy + Micro-XRCE-DDS** 25 Hz 闭环控制（`/fmu/in/vehicle_attitude_setpoint_v1`），实现滚转 `+22° → -22°` 自主 S 弯机动（稳态误差 `< 0.3°`）。

![PX4 SITL + Gazebo Harmonic 3D Demo](cessna_sitl_demo.gif)

![ROS 2 Offboard S-Turn Tracking](ros2_offboard_tracking.png)

---

### 2. 第二阶段：JSBSim 6-DOF 强化学习训练 + ONNX 跨域部署（Sim-to-PX4）
- 基于 `jsbsim` 封装对齐 PX4 Offboard `[滚转, 俯仰, 油门]` 接口的 6-DOF Gymnasium 环境（支持 `c172p` / `f16`，内置 50 Hz 姿态内环 PD 及风场/动作延迟域随机化）；
- **观测与动作映射由 `fixwing_common/fixedwing_obs.py` 唯一定义**，训练环境和 ROS 2 部署节点共用同一份代码。距离按参考转弯半径 `R_ref = V²/(g·tan35°)`、速度按巡航速度无量纲化，c172p（R_ref≈348 m）训练的策略飞 gz_rc_cessna（R_ref≈47 m）时不再手改任何系数；机型差异只体现在 `AircraftProfile`（巡航速度、安全高度带、油门标定）中；
- 决策频率训练与部署一致（5 Hz，部署节点 20 Hz 推送设定点并保持动作）；ONNX 旁附 `policy_jsbsim_fixwing.json`，观测版本不符时节点拒绝运行；
- 部署节点补齐与 A* 节点相同的反馈新鲜度检查、Offboard 进入确认、故障锁存和 Hold 交接；低空保护触发次数写入日志；
- **2026-12-11 重跑（obs v2）：** c172p 上 PPO 训练 180,000 步（seed 42），ONNX 离线评估 300 步、总奖励 591.5、捕获 3 个三维航点。同一模型在 gz_rc_cessna SITL 上捕获 3 个目标，平均推理 0.160 ms，低空保护接管 0.0% 控制周期，结束后 PX4 确认 Hold。以上为单次训练、单次实飞的结果。旧版“零样本”表述（obs v1，部署端手工缩放 9 项系数）作废。

![Sim-to-PX4 3D Pursuit Demo](sim2px4_onnx_demo.gif)

![Sim-to-PX4 Flight Analysis](sim2px4_onnx_flight.png)

---

### 3. 核心算法拓展 A：双机 JSBSim 6-DOF 1v1 红蓝空战对抗（F-16 3D 缠斗）
- 构建双 F-16 6-DOF 近距格斗环境（`air_combat_1v1/jsbsim_1v1_combat_env.py`），内置大坡度协调过载拉杆、蓝机三维爬升/俯冲蛇形规避，以及标准 **ATA（瞄准角）/ AA（进入角）/ WEZ（尾追锁定区）** 判定；
- PPO 训练并导出 `policy_1v1_f16.onnx`，单局演示见下图（单局演示不代表统计表现，统计评测见实验二）。蓝机为固定正弦蛇形脚本，不对红机做出反应。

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

#### 实验一（旧版，已由 6.1 取代）：NND vs. NSD vs. GD-DF
- 旧版消融（`exp1_delay_wind_ablation.py`）各方法增益不统一，结论以 6.1 节严格控变量版本为准，此处 11.6% 不再引用。

![Exp 1 3-Way Ablation Animation](paper_experiments/exp1_ablation_demo.gif)

![Exp 1 Delay and Wind Ablation](paper_experiments/exp1_delay_wind_comparison.png)

#### 实验二（已重写）：SITL (0 s) vs. HITL (0.6 s) 1v1 空战基准
- 旧版“PPO-DR (ONNX)”实际是增益更大（2.6 vs 2.2）、限幅更宽（68° vs 62°）、且已知延迟的提前量制导 + 小幅 RL 残差，95.8% / 91.7% 胜率不能归因于 RL，**已撤下**；下方旧动图同属此版本。
- 新版（`exp2_air_combat_benchmark.py`）：PurePursuit / LeadPursuit 使用完全相同的增益与限幅；RL 项为 v1 PPO 策略单独输出控制量；对手分固定蛇形脚本与反应式蓝机两种；每格 N=100，分别报告胜/负/坠机/平局，胜率用 Fisher 精确检验，ATA 用 Welch t 检验。**【待重跑】**

![Exp 2 Split-Screen 1v1 Combat Animation](paper_experiments/exp2_combat_ablation_demo.gif)

![Exp 2 1v1 Combat Benchmark](paper_experiments/exp2_combat_benchmark.png)

---

### 6.优化版实验（严格控变量 + 大样本 + 显著性检验）

#### 6.1 轨迹跟踪延迟补偿消融（所有方法相同增益 `KP=0.25, KV=0.75`，5 种子）
- 方法改名为 **Delay-Pred**（常速状态预测 + PD/微分平坦跟踪，无滚动优化，不称 MPC）。
- 新增 `Delay-Pred (τ̂=0.4s)`：无论真实延迟多少都按 0.4 s 补偿，用于衡量延迟失配下的鲁棒性。
- **2026-12-11 重跑结果（风 5 m/s，位置 RMSE，均值 ± 标准差）：** 延迟预测**只在大延迟下有收益**。0.6 s 时，已知 τ 预测 28.26 ± 2.03 m、τ̂=0.4 s 预测 24.47 ± 1.01 m，DF-Baseline 77.67 ± 52.26 m，分别降低 63.6% 和 68.5%。0.8 s 时，已知 τ 为 90.32 ± 55.32 m（DF 172.84 m，降低 47.7%，但方差很大），τ̂=0.4 s 仅降低 4.3%。**小延迟下反而变差**：0.2 s 时已知 τ 比 DF 高 22.5%，0.4 s 时高 84.7%（39.81 vs 21.55 m）。因此“延迟预测降低跟踪误差”只能限定在 ≥ 0.6 s 的条件下表述。0.6 s 时失配的 τ̂ 优于已知真值，原因尚未查明。

![Strict Fair Ablation Animation](paper_experiments/exp1_fair_ablation_demo.gif)

![Strict Fair Ablation](paper_experiments/exp1_fair_ablation.png)

#### 6.2 50 个随机障碍场景统计（A\* + 三次 B 样条 vs. 反应式 APF）
- 基准现在直接调用实飞节点的同一份规划/制导代码（`traj_planning_3d/astar_bspline_core.py`），两种方法共用同一延迟预测 L1 跟踪律、同一 34° 坡度限制和同一 5 m 到达半径，唯一差别是参考生成（全局规划 vs. 向量场）。
- 两种延迟工况：真实延迟 0.32 s（接近预测器假设的 0.30 s；延迟按 40 ms 控制步取整）和 0.48 s（失配）。仿真为带一阶姿态滞后的运动学质点模型，不是 JSBSim。成功率用 Fisher 精确检验。
- 旧数字（100% vs 52%、p = 1.29e-9）来自增益不同、且与实飞代码不同源的旧脚本，作废。
- **2026-12-11 重跑结果（N=50/工况）：** 成功率 A\* 46% vs APF 72%（τ=0.32 s，Fisher p = 0.014）；τ=0.48 s 时 46% vs 68%（p = 0.043）。**A\* 成功率显著低于 APF**。但 A\* 碰撞率为 0%，APF 为 28% / 32%；A\* 的最小净空 20.28 ± 1.25 m，APF 7.51 ± 8.08 m（Welch p = 3.1e-15）。A\* 的 27 次失败全部是**初始规划失败**（规划器找不到满足 34° 坡度的曲线而拒绝起飞），只要规划成功的 23 个场景全部到达。
- 规划失败原因（本地复现，27/50 一致）：失败场景的初始地速均值 18.1 m/s，成功场景 15.7 m/s（17 m/s 空速 + 4 m/s 随机风向）。但速度只解释一部分：把这 27 个场景都按 15 m/s 规划，只有 10 个能成功，其余场景的障碍布局本身就需要更急的转弯（最优候选每 4 m 转弯中位数 7.27°）。改进规划器的工作正在进行，见下方 7.2 的已知限制。

![A*+B-Spline vs Reactive APF Animation](paper_experiments/exp3_astar_vs_apf_demo.gif)

![50-Scene Planning Benchmark](paper_experiments/exp3_50scenes_planning_comparison.png)

#### 6.3 纯 RL v2（零启发式 + 4 帧历史 + PFSP 自博弈 + 能量/被锁奖励）100 局统计评测
- 自博弈对手采样改为真正的 PFSP：每代训练前测当前策略对各快照的胜率 p，按 (1−p)²+0.05 加权（旧版只按代次线性加权）。
- 评测分别报告胜 / 负 / 坠机 / 平局。旧版“0% 败率”指未被锁定也未坠机，但同一策略在 7.1 节评测中胜率只有 14%，绝大多数为平局，旧表述易误读。**【待重跑】**

![Pure RL v2 vs Reactive Blue Animation](paper_experiments/rl_v2_pure_combat_demo.gif)

![Pure RL v2 100-Episode Eval](paper_experiments/rl_v2_100ep_comparison.png)

---

### 7. 三项优化（残差 RL 三种子消融 + PX4 实机 A\*+B 样条 + 在线自适应延迟预测）

#### 7.1 3 种子显式延迟残差 RL（LeadPursuit + 4 帧残差 PPO）100 局统计消融
- 旧版按训练奖励挑出最好的一个种子再评测，存在选择偏差；胜率又对 0/1 数据用了 t 检验。按双比例检验，旧数据 73% vs 65%（N=100）的 p≈0.22，**胜率差异不显著**；ATA 的改善（31.7° vs LeadPursuit，Welch p=0.007）是旧数据中唯一显著的结果。
- 新版对三个种子分别导出、分别评测，报告种子间均值 ± 标准差（n=3）以及 300 局合并对 LeadPursuit 的 Fisher / Welch 检验。**【待重跑】**

![3-Seed Residual RL Full Combat Demo](paper_experiments/opt1_residual_rl_demo.gif)

![3-Seed Residual RL & 4-Way 100-Ep Ablation](paper_experiments/opt1_residual_rl_3seeds_eval.png)

#### 7.2 A\* + 三次 B 样条 + 延迟预测制导：PX4 SITL 闭环飞越 9 塔走廊
- ROS 2 节点（`traj_planning_3d/ros2_astar_bspline_px4_node.py`）在 **PX4 SITL + Gazebo Harmonic (`gz_rc_cessna`)** 上以 `25 Hz` 闭环飞越 9 塔障碍走廊。规划与制导数学已移到无 ROS 依赖的 `astar_bspline_core.py`，行为不变。重规划为偏离触发（每秒检查一次，偏离样条 > 20 m 时重规划），不是固定 1 Hz。
- 旧版数字（16.5 ms、终距 12.0 m、净空 16.86 m、RMSE 4.54 m）是重构前某次飞行的结果，已由下面的回归结果取代。
- **2026-12-11 Gazebo 回归（`.fixwing-runs/astar-regression-20261211-161004-8a7498/`）：** 7 个工况中 6 个 PASS（两轮无风 + 东西南北 2.5 m/s 风）。Offboard 段最小水平净空 17.26–19.52 m，切入 Hold 时距目标 2.08–3.99 m，`calm-1` 初始规划耗时 26.9 ms。`replan` 工况完成 1 次重规划并到达目标（净空 17.26 m），但因 Hold 阶段出现 4.8 s 位置遥测中断被判 FAIL；中断发生在节点停止 Offboard 约 3 s 后，前后位置只差 0.03 m，判断为仿真卡顿。跟踪 RMSE 本轮未统计。

![Live PX4 A* + Cubic B-Spline + Delay-Predictive Guidance Flight Demo](traj_planning_3d/px4_astar_bspline_demo.gif)

![Live PX4 A* + Cubic B-Spline + Delay-Predictive Guidance Flight](traj_planning_3d/px4_astar_bspline_flight.png)

#### 7.3 未知时变延迟在线辨识 + 自适应延迟预测跟踪
- 面对 `0.16 s → 0.72 s → 0.28 s` 链路延迟跳变，同增益（`KP=0.45, KV=0.95`）对比 DF-Baseline、固定 0.24 s 预测、自适应预测、真值预测（上界）。
- 旧版估计器初值 0.16 s 恰好等于真实初始延迟，“无先验”不成立；现改为从 0 开始。5 个种子只改变风向（±15°），参考轨迹与延迟曲线相同，统计意义有限。方法改名为 Delay-Pred（无滚动优化）。旧数字（26.13 m、79.6%/82.3%）作废。
- **2026-12-11 重跑结果（5 种子）：** 自适应 Delay-Pred 总 RMSE 26.31 ± 0.99 m，DF-Baseline 128.29 ± 63.75 m，固定 0.24 s 预测 147.55 ± 40.69 m，分别降低 79.5% 和 82.2%。0.72 s 高延迟段 34.32 ± 1.27 m vs DF 56.68 ± 26.13 m（降低 39.4%）。**需要注意：** 自适应方法比使用真实延迟的 Oracle（32.77 ± 1.41 m）还低 19.7%，且其延迟估计 MAE 为 0.209 s，相对 0.16–0.72 s 的真实延迟并不准。所以收益不能归因于“准确辨识了延迟”，Oracle 也不能再称为上界；这一点需要查明后再写结论。

![Online Adaptive Delay-Pred Full Demo](paper_experiments/exp4_adaptive_delay_mpc_demo.gif)

![Online Adaptive Delay-Pred under Time-Varying Delay](paper_experiments/exp4_adaptive_delay_mpc.png)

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
├── RERUN_CHECKLIST.md                             # 修订后需要重跑/复测的步骤与验收标准
├── fixwing_common/                               # 训练与部署共用（无 ROS/JSBSim 依赖）
│   ├── fixedwing_obs.py                          # 单机策略观测/动作契约 + 机型参数 (obs v2)
│   ├── geometry.py / paths.py                    # 角度、四元数、仓库相对路径w
├── tests/                                        # pytest 单元测试（观测一致性、规划核心、实验不变量）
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
│   ├── astar_bspline_core.py                     # A* + B 样条 + 延迟预测制导核心（实飞节点与基准共用）
│   ├── ros2_astar_bspline_px4_node.py            # PX4 实飞节点（I/O、安全状态机、Hold 交接）
│   ├── astar_bspline_mpc_benchmark.py            # 50 场景基准：APF vs A*+B样条，同一跟踪律（文件名沿用）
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

**已知限制（2026-12-11）：** 规划器只接受最大滚转角 34° 能飞出的曲线。在演示用的 9 障碍走廊里，最好的候选曲线每 4 m 转 5.10°。地速 18 m/s 时上限只有 4.68°，因此地速在约 17 m/s 以上时，初始规划会失败，节点报 `No initial spline meeting the turn and clearance limits` 并退出。SITL 实测巡航地速为 13.5–15.4 m/s，不受影响，但顺风工况可能触发。改进规划器的工作正在进行。

### 3. 运行第二阶段 JSBSim RL 训练与 Sim-to-PX4 跨域实飞
```bash
# 在 Windows 端重新训练 PPO 并导出 ONNX（同时写出 policy_jsbsim_fixwing.json 元数据）
python rl_jsbsim/train_ppo_and_export.py
```
训练完成后，在飞机空中盘旋时双击 `启动JSBSim_ONNX跨域实飞.bat` 即可在 QGC 实时观看 ONNX 策略接管 PX4 追击三维目标。缺少元数据或观测版本不符时，启动脚本和节点都会拒绝运行。

### 单元测试
```bash
python -m pytest tests -q
```
依赖 JSBSim / SB3 的用例在缺少对应包时自动跳过。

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
