# 修订后重跑清单（给 Codex 执行）

本清单对应 2026-12-11 的代码修订，问题说明见 `代码分析报告.md`。按顺序执行。

**执行原则：**
- 每一步的终端输出都保存到 `.fixwing-runs/rerun-20261211/` 下对应的 `.log` 文件。
- 遇到失败立即停下来报告，不要为了让测试通过而修改代码。
- 不要修改 `README.md` 里的数字，由我根据日志统一填写。

先在 PowerShell 里创建日志目录：

```powershell
cd D:\Fixwing
New-Item -ItemType Directory -Force .fixwing-runs\rerun-20261211 | Out-Null
$L = ".fixwing-runs\rerun-20261211"
```

Windows 端的 Python 先补装依赖：`pip install -r requirements.txt`（新增了 scipy 和 pytest）。

---

## 1. 单元测试（Windows Python，不需要仿真）

```powershell
python -m pytest tests -q -rs 2>&1 | Tee-Object "$L\01_pytest.log"
```

**通过标准：** 没有 failed。skipped 可以接受，但要在日志里列出跳过的原因（`-rs` 会打印）。

**2026-12-11 第三轮修订：** 前两轮在这里失败，原因是测试用了 18 m/s 地速，超出了规划器在演示走廊里能达到的范围（见 README 的"已知限制"）。第二轮加的后备候选已撤回，规划器恢复为原有的三个候选，和重构前一致。测试速度改为 SITL 实测巡航地速 15 m/s。请重跑本步并再跑一次诊断脚本（只读，不改代码）。诊断脚本默认分别检查 15 m/s 和 18 m/s：15 m/s 下应有候选通过，18 m/s 下全部被拒绝属于预期结果。

```powershell
python -m pytest tests -q -rs 2>&1 | Tee-Object "$L\01_pytest_r3.log"
python tools\diag_planner.py 2>&1 | Tee-Object "$L\01b_diag_planner_r3.log"
```

若仍有 failed，照常停下，把两份日志都发回来。

## 2. A* 节点重构后的 Gazebo 回归（WSL：Ubuntu/Jazzy + Ubuntu-22.04/Humble）

A* 节点的规划和制导代码被搬到了 `traj_planning_3d/astar_bspline_core.py`。规划和制导逻辑都没变，但必须复测确认。如果某个工况报 `No initial spline meeting the turn and clearance limits`，记下该工况名和起始地速（顺风工况可能触发，属于已知限制），照常报告，不要改代码。

1. 双击 `启动固定翼仿真_连Windows_QGC.bat`，在 QGC 里让 Cessna 起飞并进入空中 Hold。**这一步需要人工操作。**
2. 运行回归（设置 `FIXWING_NO_PAUSE`，防止 bat 卡在 pause）：

```powershell
$env:FIXWING_NO_PAUSE = "1"
& ".\一键复测Humble_A星B样条_Gazebo.bat" 2>&1 | Tee-Object "$L\02_astar_regression.log"
```

**通过标准：** 退出码为 0，所有工况都是 PASS。把日志中打印的 `matrix.csv` 路径一起报告。

**第三轮结果（2026-12-11）与放行决定：** 6/7 PASS。`replan` 失败于 `PX4 position gap was 4778.8 ms`。这个间隔出现在节点已确认 Hold、停止 Offboard 约 3 秒之后。间隔前后飞机位置只差 0.03 m，而飞机此时在盘旋，说明仿真本身卡住了，不是规划或制导的问题。该工况的规划部分正常：1 次重规划，最小净空 17.26 m。用户决定继续执行第 3–6 步。请先单独重跑一次该工况，结果另存，**无论是否通过都继续第 3 步**：

```powershell
& ".\一键复测Humble_A星B样条_Gazebo.bat" replan 2>&1 | Tee-Object "$L\02b_replan_retry.log"
```

## 3. 单机 RL 重新训练（Windows Python）

观测接口升级到 v2 后，旧的 `policy_jsbsim_fixwing.onnx` 已经不能用，必须重新训练。

```powershell
python rl_jsbsim\train_ppo_and_export.py 2>&1 | Tee-Object "$L\03_train_single_rl.log"
```

**产物：**
- `rl_jsbsim/policy_jsbsim_fixwing.onnx`
- `rl_jsbsim/policy_jsbsim_fixwing.json`（应包含 `"obs_version": 2`）
- `rl_jsbsim/rl_training_eval.png`

**报告：** 日志里 `[ONNX Eval]` 那一行（步数、总奖励、命中目标数）。命中 0 个目标也照实报告，不要调参重训。

## 4. ONNX 策略 SITL 实飞（WSL：Ubuntu/Jazzy）

前提：仿真仍在运行，飞机处于空中 Hold。

```powershell
wsl.exe -d Ubuntu -u zhu --cd /mnt/d/Fixwing -- bash tools/fixwing_sitl.sh launch onnx 2>&1 | Tee-Object "$L\04_onnx_sitl.log"
python render_sim2px4_video.py 2>&1 | Tee-Object "$L\04b_render_sim2px4.log"
```

**报告：**
- 退出码；
- 是否出现 `PX4 confirmed Hold (Loiter)`；
- 最后一行 `Targets captured=… | Avg ONNX infer=… | Low-alt guard active …%`；
- 如果中途出现 `Offboard heartbeat and attitude setpoints stopped`，附上前面的原因。

飞行日志在 `sim2px4_onnx_log.csv`，其中 `alt_guard` 列标记了低空保护接管的时刻。

## 5. 论文实验重跑（Windows Python，不需要仿真）

按下面顺序运行。顺序有依赖：第 ⑥ 步（残差 RL）要用到第 ⑤ 步（PFSP）导出的纯 RL v2 模型。

```powershell
python paper_experiments\exp1_fair_ablation.py            2>&1 | Tee-Object "$L\05a_exp1.log"
python traj_planning_3d\astar_bspline_mpc_benchmark.py    2>&1 | Tee-Object "$L\05b_exp3_50scenes.log"
python paper_experiments\exp4_adaptive_delay_mpc.py       2>&1 | Tee-Object "$L\05c_exp4.log"
python paper_experiments\exp2_air_combat_benchmark.py     2>&1 | Tee-Object "$L\05d_exp2.log"
python air_combat_1v1\train_1v1_v2_pfsp.py                2>&1 | Tee-Object "$L\05e_pfsp.log"
python air_combat_1v1\train_residual_rl_3seeds.py         2>&1 | Tee-Object "$L\05f_residual.log"
```

| 步骤 | 产物（CSV / PNG） |
|---|---|
| ① exp1 | `paper_experiments/exp1_fair_ablation.{csv,png}` |
| ② exp3 | `paper_experiments/exp3_50scenes_planning_table.csv`、`exp3_50scenes_planning_comparison.png` |
| ③ exp4 | `paper_experiments/exp4_adaptive_delay_mpc.{csv,png}` |
| ④ exp2 | `paper_experiments/exp2_combat_table.csv`、`exp2_combat_benchmark.png` |
| ⑤ PFSP | `air_combat_1v1/policy_1v1_v2_pure_rl.onnx`、`air_combat_1v1/pfsp_weights.json`、`paper_experiments/rl_v2_100ep_eval.csv` |
| ⑥ 残差 RL | `air_combat_1v1/policy_residual_rl_v2_seed{10,20,30}.onnx`、`paper_experiments/opt1_residual_rl_100ep.csv` |

## 6. 重新渲染演示视频（Windows Python）

```powershell
python paper_experiments\render_section6_videos.py 2>&1 | Tee-Object "$L\06a_render6.log"
python paper_experiments\render_section7_videos.py 2>&1 | Tee-Object "$L\06b_render7.log"
```

注意：7.2 节的视频读取 `traj_planning_3d/px4_astar_*.csv`。第 2 步回归的输出写在 `.fixwing-runs/` 下，如果要用新的飞行数据渲染，需要先把对应运行目录里的 CSV 复制过来；不复制的话，渲染的仍是旧飞行数据。

## 7. 回传给我

把下面这些告诉我：
- `.fixwing-runs/rerun-20261211/` 目录下的全部日志；
- 第 5 步列出的全部 CSV；
- 任何失败步骤的完整报错。

我会根据这些结果更新 README 中所有标注【待重跑】和【待复测】的数字，并核对结论是否还成立。
