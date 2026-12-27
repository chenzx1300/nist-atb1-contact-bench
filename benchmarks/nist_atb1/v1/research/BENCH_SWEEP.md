# 工业装配 / 接触精度开源评测集扫描（BENCH_SWEEP）

- 执行日期：2026-12-26（UTC）
- 任务：为 NIST ATB1（4 mm 销 / 0.104 mm 间隙，MuJoCo 软接触 B0 vs barrier 硬接触）的「方法先进性」找第二、第三证据；并批判性评估 GAUGE。
- 纪律：查不到就写 **UNVERIFIED**，不推测、不补全。所有事实带 URL。
- 预算使用：`web_search` 4 次 + `web_extract` 2 次（共 6/20）；GitHub REST 约 11 次（/repos ×3、/search/repositories ×6、/git/trees ×1、重定向 ×1，共 11/12）；其余元数据走 raw.githubusercontent.com、commits/*.atom、shields.io JSON、hf-mirror.com API（均不占 GitHub API 配额）。
- 原始快照存于 `raw/`（`gauge_tree.json`、`gauge_README.md`、`gh_*.json`、`finest_research_design.md`、`maniskill_peg_insertion_side.py` 等）。

---

## 0. 一句话结论

**能同时满足「≤0.1 mm 间隙 + 测接触力 + MuJoCo CPU 可跑 + 可商用许可 + 有真机数据」的只有两个：FINEST（MIT，MuJoCo+MJLab，0.01 mm 级间隙）和 QBIT（Apache-2.0，MuJoCo，力能量/力平滑度指标）。** 其余：ManiSkill3 只有 3 mm 间隙且不测力；AssembleBench 今天代码仓 404 且必须 Isaac+GPU、数据全为仿真脚本专家；GAUGE 完全没有装配/插入、也不测力，只能做旁证；CRISP 许可禁止修改、非商用。真机锚点用 ManipulationNet ATB M1（0.1/0.02 mm 档）与 LABIT 真机 wrench 数据集。

---

## 1. GAUGE 批判性评估（arXiv 2608.05948，Sage-PhysicalAI/GAUGE，MIT）

### 1.1 核实到的事实

| 项 | 结论 | 证据 |
|---|---|---|
| 许可 | MIT（GitHub API `license.spdx_id = MIT`）；数据 `license: mit` | https://github.com/Sage-PhysicalAI/GAUGE ；https://api.github.com/repos/Sage-PhysicalAI/GAUGE ；https://hf-mirror.com/api/datasets/InternRobotics/GAUGE-Dataset |
| 活跃度 | 18 stars / 1 fork；pushed_at `2026-12-23T03:52:48Z`；created `2026-08-21`；repo size ≈549 MB（主要是 media）；open_issues 3 | https://api.github.com/repos/Sage-PhysicalAI/GAUGE |
| 双仓库 | `Sage-PhysicalAI/GAUGE` 与 `InternRobotics/GAUGE` 同在（同 stars 18、同 last-commit "last wednesday"）；README 自称「本仓是 front door，组件在 InternRobotics/GAUGE」 | https://github.com/Sage-PhysicalAI/GAUGE ；https://github.com/InternRobotics/GAUGE |
| 论文 | arXiv 2608.05948，v1 2026-08-06，v2 2026-12-21（cs.AI/cs.CV/cs.RO）；作者含 Shuai Wang…Weinan Zhang（15 人） | https://arxiv.org/abs/2608.05948 |
| 任务规模 | 22 个受控任务族：刚体 8 / 柔性缆 1 / 织物 6 / 体积可变形 7；论文另有 6 个视频世界模型在 5 个刚体任务上评测 | https://arxiv.org/abs/2608.05948 ；https://github.com/Sage-PhysicalAI/GAUGE（README「Cross-Regime Physics」表） |
| 引擎覆盖 | 论文在 **14 个任务族**上跑 Isaac Sim / Genesis / Newton；仓库 `scripts/simulation/{genesis,isaacsim,newton}` 各有 14 个脚本（genesis 目录里两个文件名带空格：`foam shearing.py`、`foam twisting.py`） | https://arxiv.org/abs/2608.05948 ；`raw/gauge_tree.json`（91 条路径，无 peg/insert） |
| 刚体 8 族（逐条） | slope_contact、nonsmooth_contact、slope_slider、turntable、bouncing_ball、newtons_cradle、wall_breaking、pendulum —— 全是**单物体下落/滑动/碰撞/摆动**，无多体装配、无销孔、无间隙参数 | https://github.com/Sage-PhysicalAI/GAUGE（README 任务表）；`scripts/metrics/`（有脚本的：bouncing_ball, newtons_cradle, nonsmooth_contact, pendulum, slope_contact, slope_slider, turntable；wall_breaking 仅在 README/media，无 metrics 脚本） |
| metrics 目录 | 只有 13 个文件：`_outputs.py` + bouncing_ball, newtons_cradle, nonsmooth_contact, pendulum, slope_contact, slope_slider, turntable, foam_bending, foam_stretching, textile_bending, textile_flinging, textile_stretching（**无 peg-in-hole 文件、无 F/T 文件**；README 里的 wall_breaking 只有 media/webp，无 metrics 脚本） | `raw/gauge_tree.json`；https://github.com/Sage-PhysicalAI/GAUGE/tree/main/scripts/metrics |
| 观测量 | 刚体只给 6-DoF 位姿轨迹；织物给 marker 高斯曲率；体变形给面片面积。指标 = RMSE / DTW，外加 LSD（最长静止时长）/MTE（动量传递效率）/PD（周期）/EL（能量损失） | https://github.com/Sage-PhysicalAI/GAUGE（README「Metrics」） |
| 真机数据 | 有：约 1,560 条真实动捕 trials + 标定参数（摩擦、恢复系数、拉伸/弯曲刚度、Young、Poisson）；数据集 `InternRobotics/GAUGE-Dataset`，json + video，**9,787 个文件、约 13.2 GB**，未 gated，最后更新 2026-12-22 | https://hf-mirror.com/api/datasets/InternRobotics/GAUGE-Dataset?blobs=true ；https://github.com/Sage-PhysicalAI/GAUGE（README「Real-World Measurements」） |

### 1.2 逐条对着评审标准打分

| 标准 | GAUGE 结论 |
|---|---|
| 1 小间隙插入 | **无**。22 族中无 peg/socket/装配，无任何间隙参数；`scripts/` 下无 insertion 脚本（`raw/gauge_tree.json`） |
| 2 测接触物理量 | **不测力**。无 F/T、无穿透深度、无力-位移曲线；只有位姿轨迹 RMSE/DTW + 由轨迹反演的参数（MTE/PD/EL）。nonsmooth_contact 与 slope_contact 是唯一含多点/非光滑接触的两族 |
| 3 后端 / 能否接 barrier | IsaacSim(PhysX)、Genesis(默认/PBD/MPM)、Newton(MuJoCo/VBD)；**Newton 分支刚体走 MuJoCo**，理论上可替换接触求解器，但脚本是按「单物体自由落体/滑动」写的，接 barrier 要自己写场景 |
| 4 真机数据 | **有**（动捕，毫米级），是该基准最强的一点 |
| 5 许可 | MIT（代码 + 数据），可商用 —— 唯一「干净」的大规模基准 |
| 6 活跃度 | 18 stars、1 fork，pushed 2026-12-23；2026-08 开源数据、2026-12 才放代码和 eval toolkit（README News）。社区极小，「公认度」= 尚无第三方引用/基线复现痕迹（UNVERIFIED） |
| 7 本机可行性 | 仓库脚本是纯 Python + 引擎 API，数据 13.2 GB；要真跑 Newton/MuJoCo 分支需装 Newton（1.3.0）。**未实测**，但单场景无 GPU 依赖（UNVERIFIED 是否所有脚本都要求 GPU） |
| 8 公认度 | 2026-08 才出，stars 18；同门项目（InternRobotics）有影响力，但该基准尚未被当 baseline |

### 1.3 判断

- **不能作为「装配先进性」的主证据**：它没有装配、没有间隙、没有力，用户的核心命题（0.1 mm 间隙下 barrier 的穿透/卡死显著下降）在 GAUGE 上无法表达。一个「下落 + 滑动 + 楔块堆叠」的位姿 RMSE，与「销插入成功率/卡死/插入力曲线」不是同一类观测。
- **可以做第三证据（旁证）**：唯一有价值的两族是 `nonsmooth_contact`（楔块/棱锥堆叠，codimensional collisions）与 `slope_contact`（四面体斜坡碰撞）+ `bouncing_ball`（快速冲击，README 自承「大偏差出现在 impulsive contact」）。若 barrier 在这三族的 sim-to-real RMSE/DTW 上优于 PGS/默认软接触，可得到一句「同一接触模型在独立真机基准的冲量接触子集上也更保真」，成本低（只需读它们的场景参数 + 用 `GAUGE-Dataset` 的真实轨迹，license MIT 可安心引用）。
- **必须避开的坑**：不要引用它的视频世界模型赛道（评价 6 个 i2v 模型，与接触力学无关）；不要声称 GAUGE 有 22 族「接触力学」——刚体只有 3 族与接触/摩擦直接相关，其余是摆动/转动/织物/泡沫。

---

## 2. 候选总表

| 名字 | 链接 | 许可 | 后端 | 任务 / 间隙 | 是否测力 | 真机数据 | 活跃度（星 / 最近 push） | 接入成本 | 定位 |
|---|---|---|---|---|---|---|---|---|---|
| **FINEST** | https://github.com/Awilekong/FINEST | MIT | MuJoCo + MJLab | 10 任务（5 种销 / Type-C / USB-A / 充电器 / 齿轮×2）；**per-side 间隙 2.0/1.0/0.5/0.1/0.05/0.01 mm** | **是**（6 轴腕 wrench 观测 + 力反馈消融） | 有真机验证（论文页「same complementary pattern observed on a real robot」），数据集标注 Coming soon | 44 / 最后提交 2026-12-03 | 低（`install_only` 起步；CPU/SB3 明示支持，`--clearance-mm 0.1` 直接生成资产） | **主** |
| **QBIT** | https://github.com/djumpstre/Qbit | Apache-2.0 | MuJoCo（Python binding） | 插入基准，含 peg/hole；网格缩放 0.1% 即让力从 <0.1 N 跳到 >30 N（README 自述） | **是**（指标 = force energy、force smoothness、completion time） | 有（ROS2 真机三策略对比，论文 §real-world） | 9 / 最后提交 2025-03-08 | 中（prototype + Docker/K8s 微服务，可选本地跑） | **主**（方法/指标来源） |
| **LABIT-simulation** | https://github.com/IRP-HKA/LABIT-simulation | **仓库无 LICENSE 文件（UNVERIFIED，默认全权利保留）** | MuJoCo（Docker） | 长时程 DIN 装配（拧/放/插/卡扣），高/低公差两档；质量指标含 insertion force profiles、contact forces、几何对齐 | **是**（指标定义 + 真机 wrench） | 有：真机+仿真双环境视频；数据集 Zenodo HDF5 含 `/wrench`(3 力+3 矩)、`/pose`、`/joint_states`、RGB-D，5 个 trial | 0 / 最后提交 2026-10-06；arXiv 尚未挂（项目页 arXiv 链接是占位符） | 中（UR5e 配置、Docker；README 明说无 N 卡「comment out nvidia 行」） | 辅（真机力数据）+ 谨慎主 |
| **ManipulationNet ATB M1** | https://manipulation-net.org/tasks/peg_in_hole.html | 许可 UNVERIFIED（站点/CAD 未标） | 无仿真（真人真机基础设施） | NIST ATB M1：5 形状 × 4 间隙档 **3 / 1 / 0.1 / 0.02 mm**；20 分、3 h | **否**（每孔二值成功/跳过，无力量指标） | 真机 + 邮寄标准硬件套件（304 钢销、亚克力板、validator） | 论文 arXiv 2603.04363；站点有 leaderboard + 提交（首个提交团队 Linkerbot 2025-11-25） | 高（需硬件；作为「目标指标」不接入代码） | 辅（真机锚点） |
| **REASSEMBLE** | https://github.com/TUWIEN-ASL/REASSEMBLE | MIT | 无物理仿真基准（数据/遥操作代码；有 sim 遥操作模式） | **NIST ATB1**：pick/insert/remove/place，17 物体 | **是**（F/T 传感器 + 事件相机 + 麦克风 + 本体） | 真机 Franka，4,551 demos（4,035 成功），781 分钟 | 40 / 最后提交 2025-11-21；arXiv 2502.05086 | 低（只读数据），但数据在 TUData（外站） | 辅（真机 ATB1 F/T 参照） |
| **GAUGE** | https://github.com/Sage-PhysicalAI/GAUGE | MIT | IsaacSim / Genesis / Newton(MuJoCo) | 22 族：刚体 8、缆 1、织物 6、体变形 7；**无插入、无间隙、无装配** | **否**（仅位姿轨迹 + 参数反演） | 有（~1,560 动捕 trials，13.2 GB） | 18 / pushed 2026-12-23 | 中（只需 2–3 个刚体场景；数据 13 GB） | 不建议作主；仅旁证 |
| **AssembleBench** | https://github.com/hud-evals/assemble-bench ←**今日 HTTP 404**；数据 https://huggingface.co/datasets/hud-evals/AssembleBench | 数据 `apache-2.0`；代码仓许可 UNVERIFIED（仓不可访） | Isaac Lab Arena + Isaac Sim 6（**GPU required**, docker 明写） | 14 任务模仿 NIST ATB-1：圆/方销 4–16 mm、齿轮 3 档、螺母 M8/M12/M16；成功判据为几何就位 | **否**（观测仅 RGB + 关节/ee 位姿，无 F/T） | **无**：数据卡明写「Demonstrations are from a privileged scripted expert in Isaac Sim / Isaac Lab；Not a teleop human dataset」 | 仓不可访问；数据最后更新 2026-07-29，3.6 GB，1,355 eps | 高（Isaac + RTX；我们 CPU-only 直接排除） | **不建议** |
| **ManiSkill3 PegInsertionSide-v1** | https://github.com/mani-skill/ManiSkill | Apache-2.0（刚体任务） | SAPIEN（PhysX） | 销-横孔插入，销半径 0.015–0.025 m 随机，**孔间隙固定 `_clearance = 0.003 m`（3 mm）** | **否**（`success` 由销头位姿落在孔内判定；obs 无 force） | 无 | 3,622 / pushed 2026-08-04（最后提交 2026-08-02） | 低（`state` 模式纯 CPU；WSL 下表：CPU sim ✅ / GPU sim ❌ / 渲染 ❌） | 辅（做对照，但间隙不够） |
| **CRISP** | https://github.com/INRoL/crisp ；arXiv 2609.21761 | **自定义「CRISP License」(SNU)：仅学术非商用、禁再分发/修改/衍生/反编译** | 自研引擎（C++20，优化法碰撞 + augmented Lagrangian 求解） | 只能举两个装配例子（gear_assembly、peg）；无标准任务集/无间隙规格表 | 论文以「tight-tolerance 多接触」为卖点，是否输出力量化 UNVERIFIED | 无 | 26 / 最后提交 2026-12-13 | 高（C++/CMake/OpenGL 桌面；许可禁止改） | **不建议接入**（可作竞争工作引用） |
| **Factory**（已知，已用） | https://arxiv.org/abs/2205.03532 | NVIDIA 非商用（需复核具体仓库；本轮 GitHub 仓名未核实 → UNVERIFIED） | Isaac Gym | gear/peg insertion（含 SDF 间隙参数） | 部分（接触力/间隙可配，非标准力指标） | 无 | 本轮未复核 | 中 | 已用 |
| **IndustReal**（已知，已用） | https://github.com/NVlabs/industrealkit ；https://github.com/NVlabs/industreallib ；https://bingjietang718.github.io/pdfs/rss2023.pdf | NVIDIA license（`setup.cfg: license = NVIDIA`，非商用） | Isaac Gym | 工业装配 sim2real（peg/hole、F/T） | 是（力反馈策略） | 真机（Franka，RSS 2023） | 本轮未查星数 | 中 | 已用 |
| **AssembleBench 数据上游** `lukasskellijs/assembly_bench_2` | https://huggingface.co/datasets/lukasskellijs/assembly_bench_2 | UNVERIFIED | Isaac Sim | 同上 14 任务来源之一 | 否 | 仿真 | 数据卡提及 | — | 不建议 |

---

## 3. 逐条要点（只保留能做决策的细节）

### FINEST（最强候选）
- 标题即定位：「A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback」https://github.com/Awilekong/FINEST
- 「All ten tasks support CPU/SB3 and GPU/MJLab」——**CPU-only 明示支持**，`insert_only` 模式默认已夹持好零件 https://github.com/Awilekong/FINEST/blob/main/docs/release_scope.md
- 间隙轴：`--clearance-mm` 预设 **2 / 1 / 0.5 / 0.1 / 0.05 / 0.02 / 0.01 mm 总间隙**（= per-side 1 / 0.5 / 0.25 / 0.05 / 0.025 / 0.01 / 0.005 mm），零件尺度与间隙可解耦；**我们 ATB1 的 0.104 mm 正好落在其 0.1 mm 总间隙档附近** https://github.com/Awilekong/FINEST/blob/main/docs/research_design.md
- 齿轮/充电器等自带资产，连接器（Type-C/USB-A）总间隙 0.5 mm https://github.com/Awilekong/FINEST/blob/main/docs/release_scope.md
- 力：统一 6 轴腕 wrench 接口，支持 per-episode 去皮与 EMA 滤波；论文做 2×2 消融（direct/exploratory × 有/无 F/T）https://github.com/Awilekong/FINEST/blob/main/docs/research_design.md
- 真机：论文页称五策略上「同一互补规律在真机上复现」；但数据集尚 Coming soon（不能直接拿真机力数据） https://awilekong.github.io/FINEST-Paper/
- 风险：论文未挂 arXiv（项目页 authors：中科院自动化所 + 中关村学院等；UNVERIFIED 是否已投/中稿）；存储需自备路径（demos/ckpt 大）

### QBIT（指标来源，Apache-2.0）
- 「0.1% 网格缩放差异可让接触力从 <0.1 N 变到 >30 N」并在 MuJoCo 中做 VHACD / CoACD 凸分解对比；孔用大量小球加随机化表面粗糙度——**这正是我们「0.1 mm 级间隙对接触模型极敏感」的外部独立佐证** https://github.com/djumpstre/Qbit
- 指标：force energy、force smoothness、completion time（超越成功率），并做感知不确定性（正态噪声）+ 接触参数随机化 https://arxiv.org/abs/2503.07479
- 现状：9 stars，最后提交 2025-03-08（发表后停更），prototype + Kubernetes/ROS2；本地跑 MuJoCo 单例可行（CPU） https://github.com/djumpstre/Qbit
  
### LABIT（真机 wrench + MuJoCo，但无许可）
- 同一研究组（HKA Karlsruhe，Schempp/Friedrich，与 QBIT 同一批人）https://irp-hka.github.io/robotic-assembly-benchmark/
- 仓库顶层文件无 LICENSE（`git tree` 顶层：`.devcontainer/ docs/ src/ workcells/ .gitignore MUJOCO_LOG.TXT README.md setup.py`）https://github.com/IRP-HKA/LABIT-simulation
- 0 stars、最后提交 2026-10-06、arXiv 占位符未填 https://github.com/IRP-HKA/LABIT-simulation ；https://irp-hka.github.io/robotic-assembly-benchmark/
- 质量指标明确含 insertion force profiles / contact forces / 几何对齐 https://github.com/IRP-HKA/LABIT-simulation（README）
- 真机数据集：HDF5，`/wrench/data [N,6]`、`/pose`、`/joint_states`、`/rgb`、`/depth`，5 个 trial https://irp-hka.github.io/robotic-assembly-benchmark/dataset.html

### ManiSkill3 PegInsertionSide-v1
- 源码：`_clearance` → 孔半径 = 销半径 + 0.003 m，销半径随机 0.015–0.025 m；`max_episode_steps=100` https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/peg_insertion_side.py
- 成功判据是 `has_peg_inserted()` 的位姿区间判断，无力量/穿透项（同上）
- WSL 下系统要求表：`CPU Sim ✅ / GPU Sim ❌ / Rendering ❌` https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html

### AssembleBench
- 14 任务、DROID、NIST ATB-1、Isaac Lab Arena + Isaac Sim 6、GPU required https://github.com/hud-evals/assemble-bench（今日 404，内容取自快照/博客）；https://hud.ai/blog/assemble-benchmark
- 数据：1,355 eps / 444,651 帧 / apache-2.0 / 全脚本专家（Isaac）https://hf-mirror.com/datasets/hud-evals/AssembleBench/raw/main/README.md
- 参考 checkpoint：pi05-AssembleBench-12k、pi05-AssembleBench-cgdagger-r3（VLA 成功率导向，不测接触力）https://huggingface.co/hud-evals/AssembleBench

### ManipulationNet ATB M1
- 4 档间隙 3/1/0.1/0.02 mm，5 形状（圆/六边/三角/矩形/L），20 分、180 min、二值打分、允许遥操作模式 https://manipulation-net.org/tasks/peg_in_hole.html
- 论文 arXiv 2603.04363（ManipulationNet 基础设施）https://arxiv.org/abs/2603.04363

### REASSEMBLE
- 基于 NIST ATB1，17 物体，4,551 demos / 781 min，F/T + 事件相机 + 麦克风 https://github.com/TUWIEN-ASL/REASSEMBLE
- 数据在 https://researchdata.tuwien.ac.at/records/0ewrv-8cb44（TUData）

### CRISP
- arXiv 2609.21761（2026-09-18），自研引擎（C++20，优化法碰撞 + augmented Lagrangian 多接触求解），宣称 tight-tolerance https://arxiv.org/abs/2609.21761
- 许可全文：「Permission is hereby granted to use this software solely for academic and non-commercial research purposes… The following actions are prohibited unless explicitly authorized in writing: redistribution or sublicensing; modification or creation of derivative works; reverse engineering…」https://raw.githubusercontent.com/INRoL/crisp/main/LICENSE
- README 只需 CMake 3.20+ / C++20 / OpenGL 桌面，仓库只提供两个装配示例 + 预编译包集成说明 https://github.com/INRoL/crisp

---

## 4. Top-3 推荐

### ① FINEST —— 主证据（对抗评价的直接舞台）
- 理由：唯一同时给出「**≤0.1 mm per-side 间隙梯度** + **6 轴腕力** + **MuJoCo CPU 可跑** + **MIT** + **真机验证**」的评测集；任务形态（销孔）与我们 ATB1 4 mm 销同构，间隙轴可设成 0.1 mm 与我们的 0.104 mm 一一对应。
- 具体用法：以 `--clearance-mm 0.1`（以及 0.05 / 0.01 做扫描）在 `regular_insert` 的 circle 上生成资产 → 固定同一策略/脚本化专家 → 只替换接触参数化（MuJoCo 软接触 B0 vs barrier 硬接触）→ 报 (a) 插入成功率、(b) 最大穿透/卡死（接触力峰值、力-位移曲线）、(c) 成功时刻与力能。等于把 L1 的 PGS/CG/Newton/barrier 对照搬到公开基准上，且用别人的任务定义，先进性是外部可复现的。
- 注意：FINEST 明确「实验只做 insert_only（已夹持）」，别声称覆盖抓取；数据集 Coming soon，真机对比只能引其论文页结论。

### ② QBIT —— 第二证据（指标 + 敏感度论据，Apache-2.0）
- 理由：(a) 它公开记录了「0.1% 几何/网格差 → 力从 <0.1 N 到 >30 N」，可用来论证「0.1 mm 装配的评测必须报告接触力量，而成功率不够」；(b) force energy / force smoothness / completion time 三个质量指标可直接照搬到我们的 B0 vs barrier 对比表；(c) MuJoCo 后端、可本地单机跑（K8s 只是规模化）。
- 用法：复用其指标定义 + 球体分解的孔资产思路，把 barrier 作为「solver 维度」加入它原有的 3 策略对比，输出 quality-aware 表。风险：库小（9 stars）、2025-03 后停更、原型代码需自己包装；引用时注明其 prototype 状态。

### ③ LABIT-simulation（+ LABIT 真机 wrench 数据集，与 ManipulationNet ATB M1 作真机锚点）
- 理由：MuJoCo，且质量指标**显式包含插入力曲线/接触力/几何对齐**；配套 Zenodo 真机 HDF5 有 6 轴 wrench + RGB-D，可做 sim-to-real 的力曲线对比；任务含「高/低公差」两档，长时程，能体现「前序误差累积 → 卡死」，正好覆盖 barrier 想证明的「不卡死」。
- 必须标注的风险：该仓库**无 LICENSE 文件**，社区 0 star、arXiv 号未填；接入前先写信问作者口径，或只在论文里引用其指标定义与真机数据（不复制代码）。
- 真机锚点：ManipulationNet ATB M1 提供 **0.1 mm / 0.02 mm** 两档真机标准件与公开协议，可作为「我们的仿真结论在真机档位上是否成立」的对照目标（它只给二值成功，因此需要我们自己加力量/穿透测量才能论证）。

---

## 5. 「不建议」及理由

- **GAUGE 不作主证据**：22 族里没有一项装配/插入/间隙任务；刚体 8 族是单物体下落-滑动-摆动；只测 6-DoF 位姿轨迹的 RMSE/DTW 与由轨迹反演的参数（MTE/PD/EL），**没有 F/T、没有穿透深度、没有成功率**——无法表达「0.1 mm 间隙里卡死/穿透」；另外其一半篇幅是视频世界模型评测，与接触力学无关，引用会被审稿人反问相关性。（只建议用 `nonsmooth_contact` / `slope_contact` / `bouncing_ball` 做「冲量接触 sim-to-real 保真」旁证。）
- **AssembleBench 不建议**：代码仓 `hud-evals/assemble-bench` 今日返回 404（无法访问，许可亦 UNVERIFIED）；运行必须 Isaac Sim 6 + Isaac Lab Arena + RTX（docker 文档「GPU required」），我们 CPU-only 直接排除；数据 1,355 eps 全部来自「privileged scripted expert in Isaac Sim」（数据卡原文），**没有真机数据**，也没有力量/穿透观测——既不能做 sim2real，也不能测接触力。
- **CRISP 不建议接入**：自定义许可仅学术非商用，且**明文禁止修改与衍生作品**（我们要换/加接触求解器正是「修改」）；还需 C++20 + OpenGL 桌面；它更适合作为「contact solver 竞争工作」在 related work 里对比讨论，而不是评测载体。
- **ManiSkill3 PegInsertionSide-v1 只宜作廉价对照**：间隙写死 3 mm（比我们大 30 倍，软/硬接触差异几乎不显现）；成功靠位姿判定，obs 无 force，无真机数据。若要用，需要自己改 `_clearance` 并加力量/穿透观测——那时它已经不是「别人的基准」了。
- **REASSEMBLE 只能当数据参照**：纯真机数据集（无物理仿真、无接触模型对照），用于说明「ATB1 真机力/多模态确实存在」很有分量，但不能承载「换接触模型」的对照实验。

---

## 6. 待核实清单（UNVERIFIED，勿在正文当事实写）

1. LABIT-simulation 的代码/资产许可 —— 仓库无任何 LICENSE 文件，项目页只说网站是 CC BY-SA 4.0。
2. LABIT 的论文出处 —— 项目页 arXiv 链接是占位符 `<ARXIV PAPER ID>`。
3. LABIT-simulation 在我们 CPU-only 机器上是否真能跑通（README 只说可注释掉 nvidia 行）。
4. GAUGE 各引擎脚本在无 GPU 机器上的可运行性（README 未声明依赖；未实测）。
5. GAUGE 的「公认度」：暂无第三方复现/引用证据。
6. CRISP 是否输出力/穿透等可量化接触量（论文以多接触求解为卖点，但未见标准指标表）。
7. AssembleBench 代码仓当前许可与可获取性（404）；`lukasskellijs/assembly_bench_2` 的许可。
8. ManipulationNet 的 CAD/协议/站点数据许可（站点未标）。
9. FINEST 是否已在 arXiv/会议正式发表（项目页只有站点）。
10. Factory 仓库当前 URL/许可（本轮未核实，仅确认 IndustReal 为 NVIDIA license）。
11. FINEST 真机实验的规模（几个任务、多少次试验、是否与 ATB1 同款销孔尺寸）。
12. GAUGE 数据集单文件体积分布（总量已确认为约 13.2 GB / 9,787 文件）。

---

## 7. 复现核实的命令（可重跑）

```bash
# GitHub 元数据（省着用：60 req/h）
curl -s https://api.github.com/repos/Sage-PhysicalAI/GAUGE | jq '{license:.license.spdx_id,stars:.stargazers_count,pushed_at}'
curl -s "https://api.github.com/repos/Sage-PhysicalAI/GAUGE/git/trees/main?recursive=1" | jq -r '.tree[].path' | grep scripts

# 免配额：stars / last-commit
curl -s https://img.shields.io/github/stars/Awilekong/FINEST.json
curl -s https://github.com/Awilekong/FINEST/commits/main.atom | grep -m2 '<updated>'

# 数据集（走镜像）
curl -s "https://hf-mirror.com/api/datasets/InternRobotics/GAUGE-Dataset?blobs=true" | jq '[.siblings[].size]|add'
curl -s https://hf-mirror.com/datasets/hud-evals/AssembleBench/raw/main/README.md | head -40

# 关键源码
curl -s https://raw.githubusercontent.com/mani-skill/ManiSkill/main/mani_skill/envs/tasks/tabletop/peg_insertion_side.py | grep -n clearance
curl -s https://raw.githubusercontent.com/Awilekong/FINEST/main/docs/research_design.md | grep -n "0.1"
```

原始快照（`benchmarks/nist_atb1/v1/research/raw/`）：
`gauge_tree.json`（GAUGE 全树 91 路径）、`gauge_README.md`、`gh_GAUGE.json`（GitHub 元数据）、`gh_assemble-bench.json`（404 响应原始体）、`gh_ManiSkill.json`（重定向后元数据）、`gh_search.json`（6 次仓库搜索原始结果）、`maniskill_peg_insertion_side.py`、`finest_README.md`、`finest_research_design.md`、`labit-simulation_README.md`、`reassemble_README.md`、`djumpstre_Qbit_README.md`、`djumpstre_Qbit_LICENSE`、`INRoL_crisp_README.md`。CRISP 许可全文见 https://raw.githubusercontent.com/INRoL/crisp/main/LICENSE（未落盘，仅摘录）。
