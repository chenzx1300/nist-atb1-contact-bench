# A 族：接触与摩擦（mortar / barrier / NCP / partial slip / rolling）

调研日：2026-12-12。预算执行：`web_search` 6/6，`web_extract` 2/4，代码仓元数据用 GitHub REST API 直查（不占检索预算）。
范围：CMAME / IJNME / CompMech 2022–2026 为主，经典方法回溯原始文献；每条必须有代码仓（无码最多 1 条并标 NO CODE）。
Star / 最后 push / license 均取自 GitHub API 实测值（非页面估计）。

**先说结论（缺口映射）**：Newton 的 5 条缺口里，本族能直接补的是 **#1（接触斑 + 部分滑移）** 和 **#4（接触刚度非物理、solref 饱和）**；**#3 的 IGA/CAD 保真接触** 在本次预算内**没有找到 2022–2026 顶刊 + 公开代码的组合**（UNVERIFIED，见文末"未覆盖"）。**真正的 pre-sliding 记忆（带状态变量的部分滑移）五个方法都没给**——Liang 与 Kratos 都只是正则化 stick-slip 或 pure-slip 开关，这是自研点。

---

### A1. Kratos mortar segment-to-segment 接触（Mataix Ferrándiz et al., 博士论文 2020 / CMAME 经典线）

- **论文**：理论见 Mataix Ferrándiz, *Innovative mathematical and numerical models for studying the deformation of shells during industrial forming processes with the FEM*, UPC 博士论文 2020, Ch.4（https://upcommons.upc.edu/handle/2117/328952）；dual LM 形式源自 Popp, TUM 博士论文 2012；STS mortar 大变形原始文献 Puso & Laursen, *CMAME* 197(6–8):555–566, 2008（MOOSE 文档引用，https://mooseframework.inl.gov/source/actions/ContactAction.html）。**期刊口径说明**：这是"CMAME 经典原始文献 + 2020 工程实现"，不是 2022–2026 新文，按 BRIEF"经典方法可引原始文献"收录。
- **代码**：https://github.com/KratosMultiphysics/Kratos/tree/master/applications/ContactStructuralMechanicsApplication
  license：**自定义 BSD 变体（含"广告材料须致谢"条款，GitHub spdx = NOASSERTION）**，见 `applications/ContactStructuralMechanicsApplication/license.txt`；整库 1423★，最后 push 2026-12-11，C++；README 原文：**"since 2022 the application is in maintenance mode"**。
- **模块拆解**
  - 输入：任意 2D/3D 结构边界面；主/从自动判定（自接触可用）。
  - 离散：slave 节点切分 + master 节点沿法向投影 → mortar segments；每段 2 点 Gauss–Legendre，装配 $D_{ki}=\int_{\Gamma_c^s}N_kN_i\,d\Gamma$、$M_{kj}=\int_{\Gamma_c^s}N_kN_j(\bar x_m)\,d\Gamma$；**对偶基函数**（dual LM）使乘子可静态凝聚。
  - 求解器：**半光滑 Newton**，tangent 由 sympy **符号自动生成**（`automatic_differentiation/`）；三条执行路径——ALM / penalty / MPC（mortar 权重降为线性多点约束，等价 NTS）。
  - 接触：Coulomb（objective slip increment、**pure-slip 选项**）、Tresca 类；`custom_frictional_laws/` 为**可插拔摩擦律接口**。
  - 并行：MPI 域分解；广相 KD-tree/octree + OBB(SAT)；接触自适应重网格（MMG）。
- **解决什么**：把点对点接触换成弱形式 segment-to-segment，接触压力不再随网格跳变；乘子使 $g\to0$ 到容差而不靠 penalty 刚度。弱形式非穿透 + 加权 gap：
  $\int_{\Gamma_c^s}\delta\lambda_n\,\bar g\,d\Gamma\ge 0,\qquad \bar g_k=\tilde g_k\big/\textstyle\sum_i D_{ki}$
  ALM 更新（无刚度参数）：$p_N^{k+1}=\max\!\big(0,\;p_N^{k}-\rho\,\bar g_k\big)$
- **Newton 缺口对应**：#1（接触斑、mortar 弱形式、pure-slip）、#4（用乘子替代 shape_material_ke/kd，消除 solref 非线性饱和）。
- **集成设想**：`CollisionPipeline` 出配对后新增 `MortarInterface`（segment 生成 + $D/M$ 装配，挂在 Model/Geometry 层，输入为 trimesh）；`SolverBase` 外层加 ALM active-set（每 Newton 迭代刷新 $\max(0,\cdot)$）；摩擦律照搬 `custom_frictional_laws` 抽象成 Model 层 `FrictionLaw`，**presliding 就挂在这里**。工作量：2D 弹性 4–6 人日；3D + 摩擦 + 自接触 12–18 人日；GPU（warp/CUDA 重写几何核）另加 8–10 人日 → **合计 5–7 人周**。
- **风险**：许可含**广告致谢条款**（法务过一遍）；几何核为 FEM 网格设计，接 SDF/粒子需重写；应用维护模式（新特性无、bug 修复慢）；薄壁 CAD 件的主从翻转与自接触判定不稳；对偶基在 3D 非平面 segment 上易出负权。
- **证据等级**：**A-**（仓库树、68 个注册 condition、license、tests 逐条核实；thesis 正文未读）

---

### A2. MPM 中的 mortar STS + energetic barrier（Liang et al., CMAME 2024）— NO CODE

- **论文**：W. Liang, H. Fang, Z.-Y. Yin, J. Zhao, *A mortar segment-to-segment frictional contact approach in material point method*, **CMAME 431 (2024) 117294**，https://doi.org/10.1016/j.cma.2024.117294（PDF：http://jzhao.people.ust.hk/home/PDFs/2024-CMAME-Weijian.pdf）
- **代码**：https://github.com/WeijianLiang/mpm-mortar-contact —— **NO CODE**：仓库仅 `README.md` + `images/`（49.5 MB gif 动画），**无源码、无 license**，1★，最后 push 2024-09-11（论文正文只写 "Data will be made available on request"）。
- **模块拆解**
  - 边界顶点（boundary vertices）：**无质量/无状态**，只带位置与法向，用于精确定义接触面（绕开背景网格 mesh dependency）。
  - 权重增广（截断 fringe nodes + 保 partition of unity）：$\bar S_{Iv}=S_{Iv}m_I\big/\sum_I S_{Iv}m_I$
  - 仿射运动学更新（顶点无质量，不能直接用 APIC）：$\dot v_v=\sum_I \bar S_{Iv}\big(v_I+\omega_I\times(x_v-x_I)\big)$，$\omega_I=\frac{1}{m_I}\sum_p S_{Ip}\omega_p m_p$
  - mortar 弱形式 gap（同 A1 的 $D/M$，2 gp/segment）+ Gauss 点投影到 master。
  - 执行：**energetic barrier**（不是 penalty）；显式时间步 + **自适应步长** $\Delta t=\min\!\big(\min_k \bar g_k/g_c,\,1\big)\Delta t_0$。
  - 颗粒/连续：APIC 传递、$U_{ii}$ 主轴更新粒子域、$\alpha_{pic}$ 混合 PIC/FLIP。
- **解决什么**：MPM 单值速度场只能做非滑移不可分离接触；mortar 弱形式把强点约束变界面弱形式，barrier 严格保证非穿透且**不引入 penalty 参数**。核心势能：
  $B(g)=-\kappa\,(g-g_c)^2\ln\!\big(g/g_c\big),\quad 0<g\le g_c$（否则 0），
  $\lambda_n:=-\partial_g B=\kappa\,(g-g_c)\big[2\ln(g/g_c)-g_c/g+1\big]\to+\infty\ \text{as}\ g\to0$
  摩擦仍是**正则化 penalty**：$\lambda_\tau=\min\!\big(\kappa_\tau u_\tau,\ \mu\lambda_n\big)$ ← **无历史变量，无 presliding 记忆**。
- **Newton 缺口对应**：#1（segment-to-segment 接触斑）、#4（barrier 无刚度参数、$\kappa$ 只影响收敛不影响解）、以及隐式 MPM 的"SDF 点碰撞"（本方法把接触判定搬到 body 边界）。
- **集成设想**：Model 层加 `BoundaryVertices`（从粒子域外边界抽取、携带法向）；CollisionPipeline 用 mortar 配对替换 SDF 点对；barrier 是**势能**，直接把 $B,\nabla B,\nabla^2B$ 加进 SolverBase 的残差/Hessian（隐式 MPM 天然适配，需保证 barrier Hessian 正定 + 线搜索过滤）。工作量：边界顶点 + 权重增广 3–4 人日；mortar 矩阵装配 4–6 人日；barrier 能量/导数 + 自适应 dt 2–3 人日；隐式一致性（Hessian 正定、线搜索）3–5 人日 → **显式 3–4 人周 / 隐式 5–6 人周**。
- **风险**：显式 + barrier 必须小 dt（论文自己用自适应 dt 兜底，代价是步数）；**需按论文重实现（无码）**，但公式/算法/参数在正文齐全，可实现性高；$\kappa$ 论文里跨工况取 $10^4\sim4\times10^7$（三个量级），工业标定仍需实验；3D 需 segments→triangles、顶点法向面积加权。
- **补充（stick-slip 连续化）**：同一路线若要把 stick→slip 做成 $C^1$ 过渡，可参考 Zhao, Choo et al., *CMAME* 393 (2022) 114820, https://doi.org/10.1016/j.cma.2022.114820（smoothed friction law，**同样 NO CODE**，in-house `Geocentric` on deal.II；见 https://arxiv.org/abs/2107.05814v2）。
- **证据等级**：**A**（全文 PDF 读毕：Eq.31–50、Algorithm 1、算例参数；仓库已核实为无源码）

---

### A3. Barrier 势 + lagged 摩擦势工具箱（Li et al., ACM TOG 2020；IPC Toolkit）

- **论文**：M. Li, Z. Ferguson, T. Schneider, T. Langlois, D. Zorin, D. Panozzo, C. Jiang, D. M. Kaufman, *Incremental Potential Contact: Intersection- and Inversion-free Large Deformation Dynamics*, **ACM Trans. Graph. 39(4), Art. 49 (2020)**，项目页 https://ipc-sim.github.io/ 。**期刊口径**：TOG 不在 BRIEF 清单，按"经典方法原始文献"引用；清单内的直接后继 **BFEMP**（Li, Fang, Li, Jiang, *CMAME* 2021）与 **Zhao et al., *CMAME* 393 (2022) 114820** 都**无公开代码**，故以 toolkit 为代码载体。
- **代码**：
  - https://github.com/ipc-sim/ipc-toolkit —— **MIT**，342★，push 2026-12-11，C++/pybind11，`pip install ipctk`（README 实读）
  - https://github.com/ipc-sim/IPC —— **MIT**，711★，push 2024-03-29（参考实现）
  - https://github.com/spiriMirror/libuipc —— **Apache-2.0**，379★，push 2026-12-05（GPU 全栈，C++20）
- **模块拆解**（toolkit 的 API 就是模块边界，README 实读）
  - `ipc::CollisionMesh(vertices, edges, faces)`：统一碰撞网格（点/边/面混合）。
  - `NormalCollisions().build(mesh, vertices, dhat)`：窄相，三角形/边对，**按 $\hat d$ 过滤**。
  - `BarrierPotential(dhat, stiffness)` → `energy / gradient / hessian`：可直接当能量项塞进任意隐式求解器；**adaptive barrier stiffness** 内建。
  - `compute_collision_free_stepsize(...)`：CCD（TOI）→ 滤波线搜索，保证不穿透。
  - **smooth and lagged dissipative friction potential**：摩擦也写成势，Hessian 对称 → 与 Newton/PCG 同构。
- **解决什么**：把非穿透约束换成局部支撑的 $C^2$ 势，问题变无约束最小化，penalty 刚度不再是非物理输入，而是**数值容差**：
  $b(d)=-\kappa\,(d-\hat d)^2\ln\!\big(d/\hat d\big)$，KKT 由 barrier 自动满足：$\sum_k d_k\big(-\kappa\,\partial b/\partial d_k\big)=0$
- **Newton 缺口对应**：#4（彻底消除 solref 的非线性饱和——dt=1 ms 约 26 kN/m 的上限消失，接触力由 $\hat d$ 与 Newton 容差控制）、#1（三角面对接触斑，而非点对）。
- **集成设想**：CollisionPipeline 侧把 SDF 点对换成 `NormalCollisions`（trimesh 输入，SDF → 提取等值面即可）；SolverBase 把 barrier + 摩擦势作为能量项加入已有 Newton/PCG（Hessian 对称正定，无需改线搜索，但要接 CCD 过滤步长）；Model 层只留 `dhat`（几何容差）+ $\mu$，删掉 `shape_material_ke/kd` 语义。工作量：链接 ipctk + 能量项封装 8–12 人日；摩擦势 + lagged 迭代 4–5 人日；CCD 接入 3–4 人日；Python 原型（`pip install ipctk`）3–5 人日 → **3–4 人周**（本族最短）。
- **风险**：必须有 CCD/线搜索过滤，否则穿透；barrier 在 $\hat d$ 小、$\kappa$ 大时**病态**（作者靠 adaptive $\kappa$ 兜底，pcg 收敛会掉）；ipctk 面向三角网格，SDF/MPM 粒子要先转 collision mesh；TOG 出处不在清单（许可 MIT，无碍）。
- **证据等级**：**B+**（README/API 逐条实读 + 仓库元数据实测；TOG 论文正文未读，公式取自 IPC 论文与其公开讲义）

---

### A4. 非光滑力学 LCP 型内聚+接触（Collins-Craft et al., CMAME 2022）

- **论文**：N. A. Collins-Craft, F. Bourrier, V. Acary, *On the formulation and implementation of extrinsic cohesive zone models with contact*, **CMAME 400 (2022) 115545**，https://doi.org/10.1016/j.cma.2022.115545（PDF：https://nickcollins-craft.github.io/assets/documents/CZM-CMAME.pdf）
- **代码**：https://github.com/nickcollins-craft/On-the-formulation-and-implementation-of-extrinsic-cohesive-zone-models-with-contact —— **Apache-2.0**，3★，push 2022-09-14，Python（+ Siconos 4.4 / Gmsh 4.8 / meshio；`FEM/`、`Python/`、Zenodo 10.5281/zenodo.6939392）。
- **模块拆解**：非光滑力学（Moreau 测度）框架 → $\theta$-法时间步进 → **每步解一个 LCP**（Siconos + Lemke）→ 内聚区（extrinsic CZM）与冲击/接触统一进互补条件；含离散能量守恒证明（大时间步仍守能）。
- **解决什么**：把接触+界面脱粘写成**互补问题**而不是罚函数，从而 (i) 严格非穿透、(ii) 冲击有能量守恒保证、(iii) 大 dt 可用：
  $0\le\lambda\ \perp\ g\ge 0\quad\Longleftrightarrow\quad y=Ax+b,\ x\perp y,\ x,y\ge0$
- **Newton 缺口对应**：#1（严格 active-set 互补，可作为 Kamino/PADMM 的对照基准）、#3（界面损伤/内聚，Newton 完全缺失）。
- **集成设想**：与 Newton 已有的 Kamino(PADMM/SCC) 概念重叠，**不建议**接主求解链；建议作为 **SolverBase 的回归验证工具**（2D 小规模 LCP 精确解，用来标定 soft-constraint 与 ADMM 的误差）。工作量：接 Siconos 做 2D 验证 4–6 人日；若要做 3D 摩擦 LCP 产品化 ≥ 6 人周（**不推荐**）→ **1–2 人周（仅作验证器）**。
- **风险**：Lemke 复杂度高、只适合小规模（<10⁴ 约束）；原文限定 2D/无摩擦（作者明说 future work）；仓库仅 47 KB，脚本级、无测试；Siconos 依赖重且锁 Python 3.8；与 GPU 路线正交。
- **证据等级**：**B**（摘要 + README + Zenodo 说明 + 仓库树实测）

---

### A5. ADMM 解二阶锥互补 + 滚动/纺转摩擦（Tasora & Anitescu, IJNME 2021 → Chrono）

- **论文**：A. Tasora, M. Anitescu, *Solving variational inequalities and cone complementarity problems in nonsmooth dynamics using the alternating direction method of multipliers*, **IJNME**, https://doi.org/10.1002/nme.6693（2021，略早于 2022 窗口，按"经典方法"收录；数据可用性声明指向 Chrono）。
- **代码**：https://github.com/projectchrono/chrono —— **BSD-3-Clause**，3208★，push 2026-12-11；关键文件（仓库树实测）：`src/chrono/solver/ChSolverADMM.{h,cpp}`、`src/chrono/solver/ChConstraintRollingNormal.*`、`ChConstraintRollingTangential.*`、`src/chrono/physics/ChContactMaterialSMC.h`、`src/chrono/physics/ChContactNSCrolling.*`、`src/chrono_multicore/`（多核接触容器）、单测 `src/tests/unit_tests/smc_contact/*rolling*`。
- **模块拆解**：VI/SOCCP 形式（硬摩擦把 $\gamma$ 投到摩擦锥法锥）→ ADMM 分裂求解，利用约束 Jacobian 稀疏性 + warm start + 自适应步长；两套接触体系：**SMC**（正则化 penalty，参数可标定）与 **NSC**（Moreau 时间步进，配 `ChConstraintRolling*` 实现**滚阻/纺阻**，即滚动摩擦锥约束）。
- **解决什么**：把"刚性比悬殊 + 极硬单元"下会卡死的互补问题变成只需线性求解原语的可并行迭代：
  $\gamma\in N_{\mathcal C}(\lambda)\ \Longleftrightarrow\ \min_{v}\ \tfrac12 v^{\!\top}Mv-\dots\ \text{s.t.}\ \gamma\in N_{\mathcal C}(\lambda)$
- **Newton 缺口对应**：#1（**滚动/纺转摩擦自由度**、部分滑移在滚阻锥里的自然表达）、#4（SMC 材料参数物理可标定，NSC 则完全无刚度）。
- **集成设想**：Kamino 已有 cone 互补（SCC/PADMM），增量价值 = **滚阻/纺阻锥约束 + warm start**；Model 层加 `rolling_friction` / `spinning_friction`，在 Kamino 的锥投影里扩成 3D 滚阻锥（照 Chrono `ChConstraintRollingNormal` 的约束形式）。工作量：**2–3 人周**（本族最低，且不改时间步进）。
- **风险**：2021 非窗口内；Chrono 接触几何（bulk/mesh）与 Newton 的 SDF 不同源，法向/切向基需重算；论文自认 ADMM 在 odd mass ratios 时慢；滚阻锥会增加每步锥投影开销（粉体大 N 需 GPU 化）。
- **证据等级**：**B**（摘要 + 文件级代码核实；未读全文公式推导）

---

## Top-3 推荐（工业收益 / 工作量）

| 排名 | 方法 | 工作量 | 工业收益 | 收益/工作量 | 理由 |
|---|---|---|---|---|---|
| **1** | **A3 IPC Toolkit（barrier + lagged 摩擦势）** | **3–4 人周** | 高 | ★★★★★ | MIT 可商用、`pip install ipctk` 当天可跑原型；一举消掉缺口 #4（solref 饱和、26 kN/m 上限）与 #1（点对→面片接触斑）；能量项直接进 SolverBase，不动时间步进架构 |
| **2** | **A2 Liang MPM mortar + barrier** | 隐式 5–6 人周 | 高（粉体） | ★★★★☆ | CMAME 2024 最新、公式/参数齐全可实现；解决隐式 MPM 的 SDF 点碰撞 mesh dependency，barrier 免 $\kappa$ 调参；**唯一代价是无码需自实现** |
| **3** | **A1 Kratos mortar STS + ALM** | 5–7 人周 | 高（装配） | ★★★☆☆ | 唯一能把 preload/press-fit 做到弱形式一致性（乘子、无刚度）的路线；`custom_frictional_laws` 抽象正好是 presliding 的挂载点。风险是 BSD 广告条款 + 维护模式 |

**补充低成本项**：A5（2–3 人周）如果粉体场景的滚阻是主要误差源，应插到第 2 位——它只改 Kamino 的锥投影与 Model 参数，不碰几何核。

## 未覆盖 / 待下一轮

- **IGA / CAD 保真接触**：清单内期刊 2022–2026 的 IGA-contact 论文**未找到带公开代码者**（本次 6 次检索内；Temizer 2011 与 Dittmann 2014 均为 2011/2014 且无码）。IGA 有码清单 https://github.com/sthavishtha/list-iga-codes 里没有接触模块。**UNVERIFIED，需单独一轮**。
- **真正的 partial-slip 记忆（pre-sliding 状态变量、Boubaker/Valanis 类）**：本族 5 个方法全无（A1 pure-slip 开关、A2 正则化 penalty、A3 lagged 势无历史项、A5 滚阻锥无弹性记忆）。→ Newton 若要"装配预紧后微滑"，需在 A1 的 `FrictionLaw` 接口上自研（建议 3–4 人日的 1D Bouc-Wen/Boubaker 状态变量层 + 其在 ALM 迭代中的 return-mapping）。
