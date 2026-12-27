# F 族：开源多物理框架与耦合基础设施（preCICE / deal.II / FEniCSx / MFEM / Yade / Chrono / SOFA / MuJoCo / Taichi / Warp）

调研日：2026-12-12。预算执行：`web_search` 6/6，`web_extract` 4/4（其中 1 次 404 作废），代码仓 license / stars / 最近 commit 用 GitHub atom feed + shields.io + GitLab REST 直查（不占检索预算），Newton 自身源码用 raw.githubusercontent 直读。

**这一族不是"论文族"，判断标准只有三条**：①能不能作为 Newton 的外挂模块**直接跑在同一步进里**；②license 能不能商用；③接口层的**数据搬运代价**（进程内指针 / Python 对象 / socket / 设备缓冲）。

**先说结论**：
1. **Newton 不是"缺一个耦合框架"，而是缺一个够格的柔性体求解器槽位**。`newton.solvers.experimental.coupled` 已有 4471 行的 `SolverCoupledADMM`，接口层 `CouplingInterface` 已定义刚性-刚性 / 刚性-颗粒 / 颗粒-颗粒三类接触 + 关节代理，官方 example 就是 `example_mujoco_franka_vbd_cable_admm_solver.py`（MuJoCo 机械臂 + VBD 缆索 + ADMM）。**MuJoCo（经 MuJoCo Warp）已经是 Newton 的进程内求解器，不需要"外挂"**——这一条的答案是"已经完成了"。
2. **preCICE 不适合做主步进编排**：它是 socket/MPI 级 co-simulation + 子迭代定点加速（IQN-ILS），每次交换都有映射与通信成本，且隐式耦合要求 participant 能**回滚状态**（Newton 的 State 是 GPU 数组，回滚要整份快照）。它适合的是"Newton ↔ 厂商求解器（Abaqus/ANSYS/CalculiX）在 0.1–10 ms 窗口上松耦合"，不是 1 kHz 刚柔粉三相同步。
3. **把 deal.II/MFEM 编进 Warp 进程技术上可行但收益/工作量最差**：两者都是 host 侧 MPI+X 的 C++ FE 库，GPU 走各自后端（deal.II→Kokkos，MFEM→自有 CUDA/HIP 核），与 Warp 的 device 内存**不是同一个分配器**，每个 ADMM 子迭代都要过一次 D2H/H2D。除非只把 FEM 当"离线 ROM 生成器"。
4. **真正值得买的是 Chrono/DEM-Engine 的粉体能力**（BSD-3、GPU、明确支持 device buffer 级共仿真），对应 BRIEF 缺口 #2（MPM 无黏聚/颗粒形状）。

---

## F0. 先给接口层拆解（这是本族真正的技术内容）

四种耦合方式在 Newton 语境下的实际含义：

| 方式 | 机制 | 每步代价 | 谁能用 | Newton 里对应 |
|---|---|---|---|---|
| **A. 进程内链接（同一 solver 内）** | 同一 `wp.Model`/`wp.State`，同一 kernel launch | 0 拷贝，~10 µs 级 kernel launch | 必须用 Warp 写 | `SolverVBD`、`SolverImplicitMPM`、`SolverMuJoCo`（MJWarp 后端） |
| **B. 进程内 ADMM（跨 solver 条目）** | 每子迭代交换 `wp.array` 视图 + 求解 proximal 系统 | 0 拷贝（同 device），`iterations ×` 子求解 | 必须实现 `CouplingInterface`（12 个 kernel 方法） | `SolverCoupledADMM`（`newton/_src/solvers/coupled/`） |
| **C. 同进程、异构内存（链接 C++ 库）** | Newton 持 handle，库在自己显存里算，交换点做 D2H/H2D 或 `wp.array(ptr=...)` 包装 | 每子迭代 O(N_interface) 拷贝；1e4 点 × 6 float ≈ 240 KB，PCIe 上 ~20–40 µs，但同步点会打断流水 | deal.II / MFEM / Chrono / SOFA(C++) | 需要新写 `SolverBase` 适配层 |
| **D. 进程外 co-simulation（preCICE / socket / 文件）** | participant 各自跑，preCICE 管映射、收敛判据、加速 | 每次交换 0.5–5 ms 量级（映射 + 序列化 + socket/MPI），且**隐式耦合要状态回滚** | 任何可写 adapter 的求解器 | 无（Newton 现在没有 participant 接口） |

`CouplingInterface` 的实际方法签名（读源码确认，非文档转述）：`coupling_eval_effective_mass`、`coupling_eval_effective_mass_block`、`coupling_notify_input_state_update`、`coupling_rewind_proxy_body/particle`、`coupling_harvest_proxy_wrenches/particle_forces`、`coupling_prepare_proxy_contacts`、`coupling_supports_full_surface_soft_contacts`。
→ **关键洞察**：`coupling_rewind_*` 说明 ADMM 已经内置了"子迭代内回滚代理体"的语义，这正是 preCICE 隐式耦合最难的部分；Newton 已经用自己的方式解决了（代理体回滚，而不是全场快照）。这就是**不该引入 preCICE 做主步进**的最硬理由。

接触类型枚举（源码 `admm_contact_stream.py` / `solver_coupled_admm.py`）：`rigid-rigid`、`rigid-particle`、`particle-particle`，加 `ContactPair(source, destination)` 声明式接口，摩擦从 `shape_material_mu` / `Model.particle_mu` 推导。**没有 soft/FEM 体这一类**——这就是缺口。

---

## F1. preCICE（耦合基础设施，不是求解器）

- **论文/文档**：耦合方案与 API 见 https://precice.org/docs/configuration/basics/coupling/ ；适配器清单 https://precice.org/docs/adapters/overview/ ；直连网格 API https://precice.org/docs/couple-your-code/advanced/direct-access/
- **代码**：https://github.com/precice/precice — license **LGPL-3.0**，≈1k★，默认分支最近 commit **2026-12-09**；Python 绑定 https://github.com/precice/python-bindings （LGPL-3.0，34★，2026-11-12）。
- **模块拆解**
  - 输入：participant 各自声明 `mesh`（顶点+连通）+ `data`（标量/向量场）；`<exchange data=... mesh=... from=... to=.../>`。
  - 耦合：`serial-explicit` / `parallel-explicit` / `serial-implicit` / `parallel-implicit`；隐式用 `max-iterations` + `relative-convergence-measure`（残差 $\|H(x^k)-x^k\|_2/\|x^k\|_2$）+ 加速 `acceleration:IQN-ILS`（拟牛顿最小二乘，复用历史残差）；官方明确推荐 `parallel-implicit`（性能原因）。
  - 数据映射：最近邻/RBF/径向基，participant 间可不同网格；`api-access="true"`（v3.2 前叫 `direct-access`）允许拿对方网格顶点自己算映射，绕开 preCICE 映射器。
  - 并行：participant 内 MPI 分区 + 跨 participant 通信；直连模式下用轴对齐包围盒选区域，重叠区做**求和**语义（力要保守求和，位移要选主 rank）。
- **解决什么**：把"两个独立求解器 + 网格不匹配 + 隐式收敛"这套脏活抽成库；核心是**定点迭代 + IQN 加速**，而不是物理。
- **Newton 缺口对应**：#5（多物理耦合缺工业级界面一致性）——但只解决"编排"和"收敛判据"，不解决"界面力一致性/能量守恒"。
- **集成设想**：Newton 作为 participant 有两种接法：
  - (a) **Python 绑定 + 显式耦合**：`precice` Python API 包住 `SolverCoupledADMM.step()`，力/位姿在每窗口交换。写 `newton_precice_adapter.py`，**3–5 人日**（显式），适合 Abaqus/ANSYS 单向或弱耦合标定。
  - (b) **C++ 直链 libprecice（LGPL 动态链接可商用）+ 隐式耦合**：需要给 Newton 暴露 `save_state/restore_state`（`wp.array` 全量 clone，1e6 粒子 × 至少 3 个字段 ≈ 数十 MB/次），**10–15 人日** 原型，**+2–3 人周**做稳定性（回滚 + ADMM 双循环嵌套会让迭代数相乘）。
  - 不建议：把 preCICE 放进 1 kHz 主循环。
- **风险**：① 每次交换 ms 级开销，与 Newton 的 ms 级步长同量级——**会把 1 kHz 变成 100 Hz**（量级估算，UNVERIFIED 具体延迟）；② 隐式耦合的回滚语义与 ADMM 的 proxy rewind 语义重复且冲突；③ 官方适配器里**没有 MuJoCo、没有 Chrono、没有 SOFA**，刚体侧唯一先例是 MBDyn adapter，而它标注 "**experimental**" + "**needs a maintainer**" 且是 **GPL-3.0**（https://github.com/precice/mbdyn-adapter ）——刚体 co-sim 这条路在开源侧没有可依赖的成熟件；④ LGPL-3.0 动态链接商用 OK，但**静态链接或改源码要开源**。
- **证据等级**：**A-**（耦合方案、直连 API、适配器清单三页原文读过；延迟数字为量级估算）

---

## F2. MuJoCo Warp / MJWarp（刚体侧；Newton 已经在用）

- **文档**：https://mujoco.readthedocs.io/en/latest/mjwarp/ ；仓库 https://github.com/google-deepmind/mujoco_warp
- **代码**：license **Apache-2.0**；`google-deepmind/mujoco` 19k★ / 最近 commit 2026-12-12；MJWarp README 原文："maintained by Google DeepMind and NVIDIA **as part of the Newton project**"。
- **模块拆解**
  - 状态即 Warp 数组：`d.qpos (nworld, nq)`、`d.qvel`、`d.ctrl`、`d.site_xpos` 全是 `wp.array`（`mjw.put_model`/`mjw.make_data` 把 `mjModel`/`mjData` 拷上 device 得到 `mjw.Model`/`mjw.Data`）。→ **与 Newton 同一 device 内存，零拷贝**。
  - 求解器：MuJoCo 原生 Newton 求解器 + 稀疏 `efc.J`（>60 DoF 才启用稀疏，Aloha 例：84 MB vs 408 MB 稠密）+ **compact solver**（活动 DoF < 64 时压缩成固定 tile 做 blocked Cholesky）+ sleeping islands。
  - 性能要点：`wp.ScopedCapture()` 抓 CUDA graph 才能消除几百次 kernel launch 开销；`nconmax/njmax/nvmax` 预分配，溢出 = 未定义行为（`Data.overflow` 位掩码，**不像 CPU 版会自动 reset，NaN 会传染**）；默认**非确定性**（`DeterminismType.NONE`）。
- **解决什么**：把 MuJoCo 的约束求解器搬到 GPU 并批量化；单步延迟仍高于 CPU MuJoCo（官方明说 throughput 优化优先于 latency）。
- **Newton 缺口对应**：#4 间接（接触刚度仍走 MuJoCo solref 体系，MJWarp 不改变这一点）；对 #5 是**已经闭环的正面案例**。
- **集成设想**：**0 人日**——`SolverMuJoCo` 已支持 MJWarp 后端。真正要做的是把 MJWarp 的接触冲量以 `coupling_harvest_proxy_wrenches` 的形式回灌给 ADMM，避免 soft/MPM 侧看不到刚体接触力，**5–8 人日**。
- **风险**：① 非确定性默认开启，sim2real 复现要开 `CONTACTS` 级确定性并付排序成本；② 固定容量溢出即 UB，工业场景接触数尖峰要留 4–8× 余量；③ 单大运动链（>60 DoF 单一机构）性能不如 CPU 版；④ 依赖 NVIDIA GPU（CPU 仅调试）。
- **证据等级**：**A-**（官方文档整页读过，含字段形状与溢出语义；未跑 benchmark）

---

## F3. deal.II 9.7（通用 FE 库；唯一"许可已经彻底干净"的 FEM 选项）

- **论文**：Arndt et al., *The deal.II Library, Version 9.7*, 2025-07-22 发布，https://www.math.colostate.edu/~bangerth/publications/2025-dealii-9.7.pdf （arXiv/OSTI 同文：https://www.osti.gov/pages/servlets/purl/3006478 ）
- **代码**：https://github.com/dealii/dealii — license **Apache-2.0 WITH LLVM-exception**（`LICENSE.md` 原文确认；9.7 论文正文仍写 "in the process of relicensing … from LGPL"，**以 LICENSE.md 为准**），1.8k★，最近 commit **2026-12-11**。
- **模块拆解**
  - 离散：hp-自适应、单纯形/张量积、`MappingP1`（9.7 新增单纯形高效映射）；C++17/C++20 modules。
  - 算子：**matrix-free**（`MatrixFree` + sum-factorization，DG/FEM 统一）；9.7 新增 `Portable::MatrixFree`（**Kokkos 后端，NVIDIA/AMD/Intel GPU**），`CUDAWrappers` 已删除，`Portable::DeviceVector` 取代裸指针。
  - 并行：MPI + TaskFlow 线程 + Kokkos device；线性代数外包 PETSc/Trilinos。
  - 耦合入口：**官方 preCICE adapter**（https://github.com/precice/dealii-adapter ，在官方适配器清单内）。
- **解决什么**：给你一套能写任意弱形式的 FE 骨架 + 现代硬件上的 matrix-free 算子；不是"求解器"，是"造求解器的车床"。
- **Newton 缺口对应**：#3（金属塑性/损伤/相场）、#1（用真实 FE 接触替代 penalty）、柔性件高保真参照。
- **集成设想**：三条路，按推荐度排：
  1. **离线 ROM 生成器**（推荐）：用 deal.II 跑高保真算例 → 导出 POD/CRC 基与刚度（接 B 族文件）→ Newton 侧只做 ROM 在线评估。工作量 **8–12 人日**（含 ROM 导出格式），不碰实时性。
  2. 同进程 C++ 适配：新写 `SolverDealII : SolverBase`，在 `CouplingInterface` 12 个方法里做 host 侧实现，交换点 D2H/H2D。**25–40 人日**，且要处理 Kokkos 与 Warp 的 CUDA context 共存（同一 context 可共享指针，但生命周期归 deal.II）。
  3. preCICE participant：见 F1(a/b)。
- **风险**：① matrix-free GPU 只覆盖 `Portable::MatrixFree` 支持的算子组合，接触/大变形本构要自己写 kernel；② Kokkos 与 Warp 双运行时，显存与 stream 管理容易打架；③ 学习曲线（模板 + 1 万页文档）；④ 直接编进 Warp 进程会让构建链从"pip 装一个包"变成 CMake 全家桶，**CI 成本远大于算法成本**。
- **证据等级**：**B+**（LICENSE.md、9.7 release note、GPU wiki 读过；未编译）

---

## F4. MFEM 4.8（GPU 性能最强的开源 FE 库；许可最宽松）

- **文档/性能**：https://mfem.org/performance/ ；State of MFEM 2025：https://mfem.org/pdf/workshop25/02_Kolev_State_of_MFEM_2025.pdf
- **代码**：https://github.com/mfem/mfem — license **BSD-3-Clause**，2.3k★，最近 commit **2026-12-10**。
- **模块拆解**
  - 离散：任意阶 H1/H(curl)/H(div)/L2，tensor-product 元为主；**partial assembly**（`a->SetAssemblyLevel(AssemblyLevel::PARTIAL)`）只存 $D$、按需算 $P^T G^T B^T D B G P$，内存最优、FLOPs 近最优。
  - GPU：自 4.0（2019）起 GPU 一等公民，CUDA/HIP/OMP/SYCL 后端，CEED bake-off 基准 state-of-the-art；2025 Gordon Bell 入围：数字孪生扩到 **43,520 张 GPU（El Capitan）、1.3B DoF**（https://computing.llnl.gov/about/newsroom/mfem-workshop-2025 ）。
  - **关键限制**：partial assembly 只对 **tensor-product（四边形/六面体）** 实现，**单纯形（三角形/四面体）标注 "planned"**（mfem.org/performance 原文）——而 Newton 的 tet 网格/工业 CAD 件大量是四面体。
- **解决什么**：高阶 FE 在 GPU 上的算子评估；本质是"FE 核 + 线性代数"，不含多体、不含接触。
- **Newton 缺口对应**：#3（塑性/相场可用 MFEM 的弱形式快速搭）、#4（真实刚度）；对 #5 无帮助。
- **集成设想**：同 F3——**ROM 生成器或离线标定**（BSD-3 → 可以静态链接、可以改源码、可以闭源分发，法务零阻力）。若要做同进程 FEM，MFEM 比 deal.II 更容易嵌（小、无 heavy 依赖、CMake 干净），但 tet 上退化成 matrix-based，GPU 收益消失。**15–25 人日**（同进程 tet 版本，不含接触）。
- **风险**：① tet 上 partial assembly 未实现是**硬伤**，工业件基本是 tet；② 无接触、无本构库，等于从零写物理；③ 与 Warp 的内存/stream 互操作需要自己写 `wp.array(ptr=...)` 包装（Warp 是否支持外部 device 指针构造 array 需在 spike 里验证，**UNVERIFIED**，0.5 人日）。
- **证据等级**：**B+**（performance 页、2025 workshop 材料读过）

---

## F5. Project Chrono 10 + DEM-Engine（唯一"刚体 + FEA + DEM 全在 BSD 下且都有 GPU"的组合）

- **仓库**：https://github.com/projectchrono/chrono — license **BSD-3-Clause**，3.2k★，最近 commit **2026-12-09**，Release **10.0.0**（https://api.projectchrono.org/10.0.0/ ）；Python 接口 PyChrono。
- **模块拆解**
  - 多体：DAE 形式刚体/柔性多体，NSC（DVI）与平滑（DAE）两种接触表述。
  - FEA：`ChMesh` + ANCF cable/shell/brick、Euler-Bernoulli、**IGA beams**、BST shells；新 multiphysics 框架 `ChField*`/`ChFEModel*`/`ChFieldElement*`（tet4/hex8）+ 本构 `ChMaterial3D*`（**StVK / Neo-Hookean / Ogden** / 热 / 粘性 / 并联组合）+ `ChLinkNodeFrame` 把 FE 网格绑到刚体。
  - DEM：`chrono_dem`（Chrono::GPU 演化），CUDA **与 ROCm/HIP** 双后端（`CHRONO_GPU_BACKEND`），`chrono_multicore` 做 CPU 多核。
  - **DEM-Engine**：https://github.com/projectchrono/dem-engine ，双 GPU DEM，球簇/网格颗粒/解析边界，`pip install "deme[cuda12]"`，README 原文：**"On-device co-simulation. Exchange simulation state and forces directly with other GPU-based packages through device buffers, avoiding CPU round trips"**，并明确提到可与 Chrono 多体耦合。
  - 隐式求解：2026 arXiv 报告 cuDSS（GPU 稀疏直接法）替换 Pardiso，ANCF 4.3M 未知量线性解 25.7 s → 13.5 s（1.9×），整步 197 → 77 s（2.6×）（https://arxiv.org/abs/2612.13770 ）——**说明 Chrono 的隐式柔性体目前是"秒/步"级，不是实时**。
- **解决什么**：一个进程里同时有刚体多体、ANCF/实体 FE、GPU DEM，且接触/约束在同一 DAE 里解；这是 SOFA/MFEM/deal.II 都没有的组合。
- **Newton 缺口对应**：#2（粉体：颗粒形状 + 真实接触模型 + 黏聚可自定义）、#5（刚-柔-粉同进程耦合的现成范式）。
- **集成设想**：
  - **粉体侧**（推荐）：把 DEM-Engine 当"粉体协处理器"，Newton 传刚体 SDF/位姿到 device buffer，DEM-Engine 回传颗粒力；双向都在 GPU。**8–12 人日** 原型（Python 绑定 + device buffer 交换），**4–6 人周** 生产（时间步对齐、接触参数标定、稳定性）。
  - **柔性侧**：Chrono FEA 精度/速度都不如 MFEM/deal.II（秒级/步），只适合当"第二意见"验证器，不建议进主步进。
  - **整体替换 Newton**：不建议——Newton 的价值在 Warp 生态与 MJCF/USD 工具链，Chrono 的 Python 绑定是 pybind 但不是 Warp 数组，会丢掉零拷贝。
- **风险**：① 隐式柔性体性能差（见上）；② PyChrono 与 Warp 之间仍是 Python 对象级交互，真零拷贝要写 C++ 插件（+2 人周）；③ DEM 接触参数（刚度/阻尼/摩擦）标定工作量常被低估，工业粉体标定 2–4 周起；④ 双 GPU 限制（DEM-Engine 最多 2 卡）。
- **证据等级**：**B**（README、digest 文档、arXiv 摘要读过；未跑）

---

## F6. SOFA（柔性体/手术机器人方向最成熟，但工程化最重）

- **仓库**：https://github.com/sofa-framework/sofa — license **LGPL-2.1**，1.3k★，最近 commit **2026-12-11**；插件 SoftRobots：https://www.sofa-framework.org/applications/plugins/softrobots/ （柔性执行器建模 + 逆模型控制）；Python 接口 SofaPython3。
- **模块拆解**：场景图（Scene Graph）+ 组件化（ForceField/Mass/Solver/ConstraintCorrection）；约束求解用 Lagrange 乘子 + 约束修正（与 Newton 的 ADMM 思路同源但实现完全不同）；软体用 tet FEM + 共旋/StVK；插件生态（SoftRobots、SofaCarving、BeamAdapter、Cosserat 杆）。
- **解决什么**：软体机器人/生物力学的**交互式**仿真与逆运动学控制；生态里已有"FEM 模型求逆做任务空间控制"的实现（https://www.sofa-framework.org/applications/plugins/inverse-model-for-soft-robot-control/ ）。
- **Newton 缺口对应**：#5（柔性件槽位的算法参照）、B 族 ROM 的对照实现。
- **集成设想**：**只借算法，不集成**。SOFA 是 CPU、场景图驱动、单步 ms–10 ms 级，作为 participant 只能走 F1 的 socket 路线。若真需要它的软体本构，读 `SofaCarving`/`SoftRobots` 的约束修正与 Cosserat 实现，移植到 Warp。**借算法 5–8 人日**（读 + 复现一个 Cosserat rod / 共旋 tet）。
- **风险**：① LGPL-2.1 + 插件各自许可（部分插件 GPL），商用要逐个插件过法务；② 构建重（CMake + Qt + 一堆可选依赖），CI 不友好；③ 无 GPU 主线（CUDA 插件存在但非主路径，UNVERIFIED）；④ 社区以欧洲生物力学圈为主，工业支持弱。
- **证据等级**：**C+**（仓库元数据 + 两个官方插件页；未读源码）**——本文件里证据最弱的一条，仅作算法参照**

---

## F7. 明确"不选"的四个（含理由，避免后续重复踩坑）

| 库 | license / 元数据 | 为什么不作为模块 | 能借什么 |
|---|---|---|---|
| **Yade** (https://gitlab.com/yade-dev/trunk) | **GPL-2.0-or-later**（GitLab API `license=true` 实测），71★，last activity 2026-12-11 | GPL 传染：**不能链接进闭源 Newton**；只能进程外 co-sim，而那又回到 preCICE/socket 的延迟问题 | DEM 接触律（Hertz-Mindlin、黏聚模型）公式与标定流程，可重写进 Warp |
| **Taichi** (https://github.com/taichi-dev/taichi) | Apache-2.0，29k★，**默认分支最近 commit 2025-07-30** | **已 17 个月无提交**（相对 2026-12），依赖它做基础设施是运维风险；且是独立 DSL/运行时，与 Warp 二选一 | 稀疏网格 MPM、可微 MPM 的实现思路 |
| **FEniCSx / dolfinx** (https://github.com/FEniCS/dolfinx) | **LGPL-3.0**，1.3k★，2026-12-11；官方 preCICE adapter：https://github.com/precice/fenicsx-adapter | UFL→C 代码生成，**无原生 GPU 后端**（CPU MPI 为主，UNVERIFIED 细节）；作为 participant 只能走 F1 | 弱形式 DSL 用于**离线生成** ROM/算子；#3 的相场/塑性原型开发最快 |
| **Warp** (https://github.com/NVIDIA/warp) | Apache-2.0，7.4k★，2026-12-11 | 不是候选，是**底座**：Newton 的一切零拷贝都建立在"同 device、同 `wp.array`"上 | 一切 |
| **preCICE 参考对照：Kratos** | BSD 变体（NOASSERTION），1423★，Contact 应用 2022 起维护模式（见 A_contact.md） | 同上：C++ 大库，接触应用停更 | mortar/ALM 实现参考 |

---

## F8. 工作量汇总（估算，非实测）

| 路线 | 内容 | 原型 | 生产化 | 主要成本项 |
|---|---|---|---|---|
| **A. 扩 ADMM** | 新增 `SolverFEM`（Warp 写 tet/hex FEM + 共旋/StVK），实现 `CouplingInterface` | 10–15 人日 | +4–6 人周 | 本构 + 界面力一致性 + 收敛监控 |
| **A′. 扩 ADMM（轻）** | 只把 VBD 的 soft body 升级到 FEM 级刚度 + 加黏聚 MPM | 8–10 人日 | +2–3 人周 | 材料标定 |
| **B. preCICE 外部编排** | Python adapter 显式 | 3–5 人日 | +1–2 人周 | 窗口对齐、映射 |
| **B′. preCICE 隐式** | C++ 直链 + state 快照回滚 + IQN | 10–15 人日 | +3–4 人周 | GPU 状态回滚、双循环迭代爆炸 |
| **C. 编进 Warp 进程** | MFEM tet（退化 matrix-based）或 deal.II Kokkos | 25–40 人日 | +6–10 人周 | 双运行时、CMake/CI、显存管理 |
| **D. Chrono DEM-Engine** | device buffer 双向粉体耦合 | 8–12 人日 | +4–6 人周 | 接触参数标定、时间步对齐 |
| **E. ROM 离线（deal.II/MFEM/FEniCSx）** | 高保真 → POD/DEIM 导出 → Newton 在线 | 8–12 人日 | +2 人周 | 与 B 族文件的格式约定 |

---

## F9. Top-3（按 工业收益 / 工作量 比排序）

**#1 — 扩展现有 `SolverCoupledADMM`，补一个 Warp 原生 FEM 槽位（路线 A′）。**
理由：`CouplingInterface` + `ContactPair` + proxy rewind 已经把手最脏的部分（跨求解器接触、回滚、有效质量）做完了，官方 example 就是 MuJoCo+VBD+ADMM；缺的只是"比 VBD 更硬的本构"。零新依赖、零许可风险、零 IPC 延迟。收益直接打在 BRIEF 缺口 #5（界面一致性）与 #1（接触刚度物理化）上。**8–10 人日出可跑原型**。

**#2 — Chrono / DEM-Engine 作为粉体协处理器（路线 D）。**
理由：唯一同时满足 BSD-3 + GPU + 颗粒形状 + **device buffer 级共仿真**的选项，正对 BRIEF 缺口 #2（MPM 无黏聚/颗粒形状/含水率）。工作量 8–12 人日原型，比自研黏聚 MPM 便宜。风险是标定 2–4 周，但那笔钱无论走哪条路都要花。

**#3 — preCICE 只作为"厂商求解器网关"（路线 B）。**
理由：LGPL-3.0 动态链接可商用，官方 adapter 覆盖 CalculiX/code_aster/deal.II/FEniCSx/DUNE/OpenFOAM/SU2——即"客户已经有 Abaqus/ANSYS/CalculiX 模型"时，这是唯一低风险接入方式。**明确限定在 0.1–10 ms 窗口的松耦合/标定/验收场景，不进 1 kHz 主循环**。若强行做主步进，每次交换的 ms 级开销会吃掉整个实时预算，且隐式回滚与 ADMM 的 proxy rewind 语义冲突。

**不推荐**：把 deal.II/MFEM 编进 Warp 进程做主步进（25–40 人日换一个"每子迭代过 PCIe"的 FEM，收益不抵成本）；用 Yade（GPL）；用 Taichi（停更 17 个月）。

---

## 附：待验证清单（交给 spike，合计 ~3 人日）

1. `wp.array(ptr=<device_ptr>, shape=..., dtype=..., device=...)` 是否支持外部 device 指针（决定 F3/F4 能否真零拷贝）——0.5 人日。
2. MJWarp 的 `Data.efc` 冲量能否在不破坏 CUDA graph 的前提下被 Newton 侧读取（决定 F2 的接触力回灌方案）——1 人日。
3. `SolverCoupledADMM` 在 3 个 solver entry + 4 次 ADMM 迭代下的实际步长耗时（决定 ADMM 是否够用，还是必须降迭代数）——1 人日。
4. preCICE Python 绑定在 1e4 界面点、1 kHz 窗口下的单次交换延迟实测（替代本文的量级估算）——0.5 人日。
