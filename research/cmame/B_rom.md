# B 族：降阶 / 超降阶 ROM（POD·DEIM·ECM·ECSW·HHR）— 有公开代码的方法

调研范围：CMAME / IJNME / Computational Mechanics / ACME，2022–2026 为主，经典原始文献可引。
关注点：能否做成 Newton 的 `SolverBase` 后端，**毫秒级 rollout** 供参数标定 / RL / MPC，并与 MuJoCo 刚体经 coupled ADMM 耦合。
检索预算：6 次 web_search + 1 次 web_extract（其余元数据用 GitHub/GitLab API + raw 文件核对，均为 2026-12-12 实拉）。

> 记号：`Φ ∈ R^{n×k}` POD 基，`a ∈ R^k` 广义坐标，`u = ū + Φa`；`f_int` 内力，`K` 切线刚度，`B_g` 积分点应变-位移矩阵，`w_g` 积分权重，`RID` 降阶积分域，`λ` 接触乘子。

---

## 0. 一句话结论（先给判断）

- **纯 POD-Galerkin 不够用**：内力装配仍要遍历全部单元，Newton 的瓶颈（tet 内力 + 接触检测）不会被削掉，只有 `O(n)→O(k)` 的线性代数收益。
- **真正的加速来自"积分点抽样"（ECM/ECSW）**，把 `Σ_{g=1}^{n_g}` 换成 `Σ_{g∈S, |S|≈50–200}`，这是 Newton 端最便宜、最可落地的一层。
- **接触必须用 HHR 式"混合"策略**：位移用经验模态、乘子保留物理节点自由度（对偶基限制到 RID）。这样接触力仍是牛顿量纲，能直接喂给 Newton 现有的冲量/力约定与 ADMM 界面，不需要重标定 `solref/solimp`。
- 6 个方法里只有 **HHR 没有代码**（CEA/code_aster 内部实现），其余 5 个都有可访问仓库。

---

### 1. Hybrid Hyper-Reduction (HHR)（Fauque et al., IJNME 2018；Le Berre et al., 2022–2025）

- 论文：
  - Fauque, Ramière, Ryckelynck, *Hybrid hyper-reduced modeling for contact mechanics problems*, **IJNME** 115(1), 2018 — https://onlinelibrary.wiley.com/doi/10.1002/nme.5798 （DOI: 10.1002/nme.5798）
  - Le Berre, Ramière, Fauque, Ryckelynck, *Condition Number and Clustering-Based Efficiency Improvement of Reduced-Order Solvers for Contact Problems Using Lagrange Multipliers*, **Mathematics** 10(9):1495, 2022 — https://www.mdpi.com/2227-7390/10/9/1495
  - Le Berre 博士论文（含 a priori / a posteriori 误差界、非匹配网格推广），2022 — https://pastel.hal.science/tel-04438231
  - 非匹配网格（node-to-surface）+ 非线性材料 + 准牛顿：CEA 预印本 2025 — https://cea.hal.science/cea-04996597v1 ，https://cea.hal.science/cea-04911625
  - 误差分析（ICCM 2023 摘要）— https://hal.science/hal-04088245
- 代码：**NO CODE**。CEA（核燃料元件仿真）+ Mines Paris 的内部栈（code_aster + 自研 python 驱动），论文与 HAL 页面均未给出仓库；GitLab 公开项目搜索无命中（2026-12-12 检索）。按简报规则，本文件仅此 1 条标 NO CODE。
- 模块拆解：
  - 输入/离线：FOM 快照 → POD 得 `Φ`（只对位移）；RID 由 (a) 接触区单元 + (b) DEIM/EIM 在残差上选的 "magic" 单元 (c) 邻居层 三部分并集构成。
  - 离散：混合基 —— 位移 `u_h = ū + Φa`（经验模态），乘子 `λ_h` **直接用 FOM 的节点基限制到 RID**（`λ_RID ∈ R^{n_c^{RID}}`，不做 POD 压缩）。
  - 求解器：保留 FOM 的鞍点结构，用 active-set / Lemke 处理 `λ ≥ 0`，Newton 迭代在 `(a, λ_RID)` 上。
  - 接触/本构：Signorini 条件**在 RID 内逐点精确验证**（不投影）；本构只在 RID 积分点积分（非线性材料也因此被超降阶）。
  - 并行：离线快照生成 MPI 并行；在线问题是小规模稠密，串行即可。
- 解决什么：让"用 Lagrange 乘子的接触问题"能降阶——乘子非负约束使 `λ` 不可 POD 压缩，HHR 改成"域限制"而非"基压缩"，并保持鞍点良态。
  关键公式（混合鞍点 + 非负约束）：$\begin{bmatrix}\Phi^\top K \Phi & \Phi^\top B_{RID}^\top \\ B_{RID}\Phi & 0\end{bmatrix}\begin{bmatrix}a\\ \lambda_{RID}\end{bmatrix} = \begin{bmatrix}\Phi^\top(f_{ext}-f_{int})\\ -g_{RID}\end{bmatrix}$，$\lambda_{RID}\ge 0,\; g_{RID}\ge 0,\; \lambda_{RID}^\top g_{RID}=0$；
  良态条件是投影接触刚度 `B_RID Φ` 行满秩，需按条件数富化 `Φ`（论文给出两种富化策略 + 参数空间聚类分段低秩）。
  误差：因为对偶基是 FE 基的限制，得到 **Céa 型** 界 $\|u-\hat u\| \le C \inf_{v\in span\Phi}\|u-v\|$（只依赖主基），而非 Brezzi 型混合界；对偶误差 $\|\lambda-\hat\lambda\| \le \|u-\hat u\|/\beta_{HHR}$。
- Newton 缺口对应：**缺口 1（无 ROM 后端）+ 缺口 4（接触参数非物理）+ 缺口 5（ADMM 界面一致性）**。这是唯一同时解决"接触 + 降阶"的路径。
- 集成设想：
  - 新 `HhrSolver : SolverBase`。`Model` 层加 `reduced_basis_`(Φ) + `rid_element_ids_`；`CollisionPipeline` **完全复用**（全阶接触检测，代价可接受，因为检测在 BVH 上是 `O(log n)`），只把候选面**过滤到 RID** 后再生成乘子行。
  - 鞍点块 `ΦᵀKΦ`（k×k，k≈10–40）在 kernel 里直接 Cholesky/active-set；接触块保留节点乘子，输出仍是**牛顿**，可原样交给现有 ADMM 界面力聚合。
  - 工作量：RID 构建 + POD 训练脚本 **8 pd**；对偶基限制与 inf-sup 富化/条件数控制 **10 pd**；广义鞍点求解器（含非对称 node-to-surface 分支）**8 pd**；与 CollisionPipeline/model 的接触点映射 **5 pd**；a posteriori 误差估计 + 回退策略 **5 pd**。合计 **≈36 pd（7 人周）**，无参考代码，是 6 条里最贵的。
- 风险：① inf-sup/条件数——`Φ` 富化不当会导致乘子振荡，工业件上需聚类；② 无代码，全部自研，论文公式在非对称（node-to-surface）情形下只给了"专用求解器"描述，细节缺失 → 有返工风险；③ 接触斑移动大时 RID 需重建，实时性下降；④ 许可干净（自研），但 CEA 的测试算例不可得，只能用 Newton 自带场景自建 benchmark。
- 证据等级：**B**（读过 4 篇摘要 + 博士论文摘要，代码确认为无）。

---

### 2. Empirical Cubature Method（ECM / CECM）（Hernández et al., CMAME 2017；CECM, CMAME 2023）

- 论文：
  - Hernández, Caicedo, Ferrer, *Dimensional hyper-reduction of nonlinear finite element models via empirical cubature*, **CMAME** 313:687–722, 2017 — https://doi.org/10.1016/j.cma.2016.10.022 （open access: https://www.sciencedirect.com/science/article/pii/S004578251631355X）
  - *CECM: A continuous empirical cubature method with application to the dimensional hyperreduction of parameterized finite element models*, **CMAME** 2023 — https://www.sciencedirect.com/science/article/pii/S004578252300676X （卷/DOI UNVERIFIED，仅拿到 PII）
- 代码：https://github.com/Rbravo555/CECM-continuous-empirical-cubature-method （**Matlab**；**无 LICENSE 文件**——`main/master` 下 `LICENSE/.md/.txt` 全部 404，2026-12-12 核实；stars/最近提交 UNVERIFIED，GitHub API 触发限流）。算法本身可照论文复现，代码仅作参考。
- 模块拆解：
  - 输入：FOM 在不同参数下的**积分点内力快照** `f_int^{(s)}(x_g)`（s=1..S）。
  - 离散：对内力做 partitioned SVD 得到正交基 `{b_j}`；在正交基（而非快照）上做贪心选点 + 最小二乘求权重，几乎不需要 NNLS。
  - 求解器：替换装配循环 `Σ_{g=1}^{n_g} w_g B_g^\top σ_g` → `Σ_{g∈S} α_g B_g^\top σ_g`，`|S| ≈ p`（内力模态数，通常 30–200），实测降 3 个数量级积分点。
  - 接触/本构：只影响内力积分路径，本构调用次数同比例下降（对塑性/超弹最划算）；接触项不参与。
  - 并行：选点是 offline 一次性；online 天然易并行/可上 GPU（稀疏点集 → gather/scatter）。
- 解决什么：把"每个单元都算本构"降成"只在几十个加权点上算"，同时**精确保持总体积分**（$\sum_{g\in S}\alpha_g \int_{\Omega_g} = |\Omega|$），避免常值力漂移。
  关键公式：$\min_{S,\alpha}\ \big\| G - B_S\,\alpha \big\|_F^2,\quad \alpha\ge 0$，其中 $G$ 为内力模态矩阵，$B_S=[b_{g}]_{g\in S}$；CECM 进一步把点位置连续化（元素内多项式拟合 + 稀疏化）以得到更少、更准的点。
- Newton 缺口对应：**缺口 1**（唯一直接切"内力装配"这一最大开销的方法），对缺口 3（塑性/损伤）也有放大效应——本构越贵收益越大。
- 集成设想：
  - 不新建 SolverBase，而是给现有 `Style3D` / `Implicit MPM` / tet XPBD 的**装配层**加一个 `HyperReducedIntegrator`：`Model` 里存 `quad_points_S`, `weights_α`, `basis_Φ`；`eval_residual` 先 `u = ū + Φa` 再只遍历 S。
  - 工作量：照论文实现选点+权重（Python/numpy，含 partitioned SVD 与贪心）**4 pd**；接入 Newton 内力装配与 shape function 映射 **3 pd**；能量误差/SPD/力平衡回归测试 **2 pd**。合计 **≈9 pd（≈2 人周）**，是性价比最高的一条。
  - 附带收益：`α_g` 是**物理量纲的积分权重**，可解释、可审计，工业标定文档友好。
- 风险：① 负权重/近零权重造成切线刚度非对称或丢失 SPD → Newton 收敛退化（用 NNLS + 每步检查最小特征值）；② 参数外推时选点集失效（需按参数分箱，配 pECSW 思路）；③ CECM 代码无 LICENSE，只能"读算法不复制代码"；④ 选点依赖本构调用的梯度可用性（对非光滑本构要小心）。
- 证据等级：**B**（摘要逐字读过 + 仓库存在性与 LICENSE 状态实测；未读全文算法伪码）。

---

### 3. ECSW in libROM（Farhat et al., CMAME 2015 原始方法；LLNL libROM 实现）

- 论文：Farhat, Chapman, Avery, *Structure-preserving, stability, and accuracy properties of the energy-conserving sampling and weighting method for the hyper reduction of nonlinear finite element dynamic models*, **IJNME** 102(5):1077–1110, 2015（方法原始文献，经典可引）；parametric 扩展 pECSW：**Computational Mechanics** 73:1401, 2023 — https://ui.adsabs.harvard.edu/abs/2023CompM..73.1401B/abstract （作者/DOI 未逐字核实，UNVERIFIED）；ECSW 在非线性 Petrov-Galerkin 上的系统化：https://arxiv.org/abs/2008.02891
- 代码：https://github.com/LLNL/libROM — **MIT + Apache-2.0 双许可**（README 明确；≤commit 299876e 之前为 BSD-3），**244 stars**，**最后 push 2026-05-14**（GitHub API，2026-12-12）。C++/MPI，含 `Projection-based hyper-reduction` 与 `EQP (quadrature-based hyper-reduction sampling)`；Python 绑定 https://github.com/LLNL/pylibROM 。
- 模块拆解：
  - 输入：训练集的**单元级**内力贡献 `f_e^{(s)}`（element-level，不是积分点级——比 ECM 粗但更稳）。
  - 离散：对每个单元求权重 `ξ_e ≥ 0`，训练目标是最小化投影内力误差；`ξ_e` 允许 >1（"放大"少数关键单元）。
  - 求解器：online 用稀疏单元集装配，保持**能量守恒/结构保持**（对二阶动力学尤其重要，长时间 rollout 不漂移）。
  - 接触/本构：与 ECM 同层（内力装配），不涉及接触；对高度非线性本构（塑性、接触邻域）鲁棒性口碑好。
  - 并行：MPI 分布式 + 单元级并行；GPU 无（`UNVERIFIED`，README 未列 GPU 后端）。
- 解决什么：用"少数单元 + 权重"替代全单元装配，且**保证离散能量不增**，适合长时间/毫秒步长的 rollout。
  关键公式：$\min_{\xi}\ \big\|\sum_e \xi_e\, \Phi^\top f_e^{(s)} - \Phi^\top f^{(s)}\big\|_2^2,\ \ \xi_e\ge 0$，并要求 $\sum_e \xi_e \,\mathbf{1} = n_e$（一阶守恒）。
- Newton 缺口对应：**缺口 1**；额外好处是"长时稳定"契合 RL/MPC 的万步 rollout。
- 集成设想：把 libROM 的 NNLS 训练器（~200 行）移植成 Python 模块，训练产物 `(element_ids, ξ)` 存进 `Model`；装配走 `eval_residual` 的稀疏分支。libROM 本体 C++/MPI，**不直接链接**（Newton 是 Python/CUDA 栈）。
  - 工作量：训练器移植 **5 pd**；单元级力簿记（Newton 的 tet/粒子→单元映射）**4 pd**；稳定性/能量漂移测试 **3 pd**。合计 **≈12 pd（2.5 人周）**。
- 风险：① 单元级抽样比积分点级粗，单元很少时压缩率上不去；② `ξ_e > 1` 会让"单元刚度"不再物理，若 Newton 层还想要真实刚度（shape_material_ke）需双轨；③ 无 GPU；④ pECSW 的参数依赖性需要额外分箱。
- 证据等级：**B**（README/license/stars/最近提交实测，方法描述来自摘要）。

---

### 4. pyMOR：DEIM/EIM + 参数化算子插值（Python 生态，最省集成摩擦）

- 论文/软件：pyMOR 本体为软件（JOSS/文档），核心方法原始文献为 Barrault et al. 2004（EIM）与 Chaturantabut & Sorensen 2010（DEIM），经典可引；参数化算子的"经验插值"见 pyMOR 文档 `pymor.operators.interfaces` / `EmpiricalInterpolated` 相关教程 — https://docs.pymor.org/
- 代码：https://github.com/pymor/pyMOR — **BSD-2-Clause**（LICENSE.txt 逐字核实：两条条款、无 endorsement 条款），**353 stars**，**最后 push 2026-12-11**，**最新 release 2026.2.0（2026-12-11）**（GitHub API + releases API，2026-12-12）。纯 Python + numpy/scipy，可选 MPI/并行。
- 模块拆解：
  - 输入：`Model`/`Operator` 抽象（`apply`, `apply_adjoint`, `assemble`）+ 参数 `mu`；`VectorSpace`/`VectorArray` 管快照。
  - 离散：`reduce` 走 Galerkin/Petrov-Galerkin 投影；`DEIM`/`EIM` 提供非线性项插值；`EmpiricalInterpolated` 把"参数→算子"做经验插值，这是**参数化 ROM** 的现成部件。
  - 求解器：`StationaryModel`/`InstationaryModel` + `newton` 求解器封装（pyMOR 自带 Newton），可直接驱动减阶残差。
  - 接触/本构：无接触模块；本构通过"用户 Operator"接入。
  - 并行：numpy 单机；MPI 通过 `pymor.tools.mpi`（实验性）。
- 解决什么：给出"参数 → 减阶算子"的通用管线，使 `A(μ) = Σ θ_i(μ) A_i` 或经验插值在参数变化时仍毫秒级评估；DEIM 把非线性项从 `O(n)` 降到 `O(k·m)`。
  关键公式：$\hat f(u) \approx U_f (P^\top U_f)^{-1} P^\top f(u)$（DEIM，$P$ 为抽样矩阵），从而 $\Phi^\top \hat f(\bar u + \Phi a)$ 只需 `m` 次分量评估。
- Newton 缺口对应：**缺口 1**（脚手架/参数化能力），是把它做成 `SolverBase` 最快的一条路（同语言、同 numpy 习惯）。
- 集成设想：写 `PyMORSolver(SolverBase)`，把 Newton 的 tet 系统包成 `pymor.models.InstationaryModel`（`M`, `D`, `K(μ)`，`f(μ)`），`integrate()` 里 `rom = model.reduce(Φ)`，每步只解 `k×k`；接触仍由 `CollisionPipeline` 处理，作为额外的 `Operator`（乘子行）挂到鞍点块上。
  - 工作量：`SolverBase` 适配器 + 算子包装 **8 pd**；参数化（`μ` = E/ν/摩擦/几何缩放）与 `EmpiricalInterpolated` **5 pd**；与 MuJoCo 的 ADMM 界面同步 **5 pd**；测试/文档 **2 pd**。合计 **≈20 pd（4 人周）**。
- 风险：① pyMOR 的 `Model` 抽象与 Newton 的"粒子/无网格 + 每步重建拓扑"范式不匹配，MPM/粒子路径要额外适配；② DEIM 的抽样矩阵是**行抽样**，对 Newton 的 gather 式 kernel 友好但会打乱内存局部性；③ 许可最干净，但**性能天花板在 numpy**，要 1 kHz 需 C++/CUDA 重写核心（届时 pyMOR 只剩离线角色）。
- 证据等级：**B**（LICENSE/版本/仓库状态实测，文档结构基于公开文档）。

---

### 5. genericROM：非侵入式工业 ROM + 分布式并行（Safran，工程化最成熟）

- 论文/软件：Safran 官方库；方法学见文档 "Methodology / Numerical methods"（https://genericrom.readthedocs.io/en/latest/ ）与 EMS Magazine 综述 *Learning large-scale industrial physics simulations* — https://euromathsoc.org/magazine/articles/233 （明确列出 genericROM/Mordicus/Muscat，MIT 或 BSD3 + conda-forge 发布策略）；配套书章节 Ryckelynck, Casenave, Akkari, *Manifold Learning: Model Reduction in Engineering*, Springer 2024（UNVERIFIED 具体页码）。
- 代码：https://gitlab.com/drti/genericrom — **BSD 3-Clause**（LICENSE 核实），**2 stars**，**最后活动 2025-09-09**，创建 2022-05-04（GitLab API，2026-12-12）。依赖 Mordicus（https://gitlab.com/mor_dicus/mordicus）+ Muscat（BSD-3）；非线性本构需 MFront/MGIS 或 Z-mat（可选，闭源许可自负）。
- 模块拆解：
  - 输入：**商业软件（code_aster/Abaqus）算出的快照**，不需要改 FOM 装配例程（非侵入）。
  - 离散：物理 ROM（解同一套方程）、POD/SVD 基 + 超降阶；支持非线性力学与非线性瞬态热。
  - 求解器：`Scenario`/`OperatorCompression` 管线：online 阶段只做 `k×k` 系统 + 超降阶积分点上的本构（MFront 通用本构库）。
  - 接触/本构：**无接触模块**（接触仍是 FOM 侧）；本构通过 MFront 覆盖 J2/粘弹/各向异性（对 Newton 缺口 3 有意义）。
  - 并行：MPI 分布式内存，可处理大规模工业问题（EMS 文中明确）。
- 解决什么：把"工业 CAE 快照 → 参数化物理 ROM → 毫秒在线"的全流程工程化，含数据模型（Mordicus）与网格工具（Muscat）。
  关键公式：与 2 相同的高维超降阶投影 $\hat f_{int} = \sum_{g\in S}\alpha_g B_g^\top\sigma(\bar\varepsilon + B_g\Phi a)$，外加参数化算子压缩/插值。
- Newton 缺口对应：**缺口 1 + 缺口 3**（MFront 本构库可直接借来做塑性/粘弹的 offline 训练器）。
- 集成设想：不把 genericROM 当 SolverBase（它是 Python 包 + code_aster 生态，依赖重），而是当**离线训练工具链**：用它从 Newton 自己的 FOM rollout 生成快照、做 ECM 选点与本构标定，产物（`Φ`, `(w_g, g)`）以 npz 存给 Newton kernel。
  - 工作量：数据管道（Newton 快照 → Mordicus 数据模型）**6 pd**；MFront 本构接入（若需塑性）**8 pd**；其余复用第 2 条。合计 **≈14 pd（3 人周）**，其中一半只在需要塑性时才付。
- 风险：① 依赖链重（Mordicus/Muscat/MFront/conda），CI 与部署成本高；② 非侵入 → 无法利用 Newton 的 GPU kernel，online 阶段性能不如自研；③ 2 stars/39 commits，社区支持弱（Safran 内部驱动）；④ 无接触。
- 证据等级：**B**（README/文档首页/GitLab API 实测）。

---

### 6. Operator-inference 子结构接触 ROM（Manvelyan-Stroot et al., Computational Mechanics 2026）

- 论文：Manvelyan-Stroot, Filanova, Pontes Duff, Benner, Wever, *Inference of substructured reduced-order models for dynamic contact from contact-free simulations*, **Computational Mechanics**, 2026 — https://link.springer.com/article/10.1007/s00466-026-02848-w ；预印本 arXiv:2505.18050（作者、摘要核实）— https://arxiv.org/abs/2505.18050
- 代码：https://gitlab.mpi-magdeburg.mpg.de/filanova/contact_opinf — 仓库存在（HTTP 200，2026-12-12），但被 Anubis 反爬墙拦截，**README/许可/内容均 UNVERIFIED**（未能读到 license）。
- 模块拆解：
  - 输入：**无接触**工况的 FOM 快照（位移/速度），不需要访问系统矩阵（针对商业软件黑盒）。
  - 离散：Craig–Bampton 式子结构 + operator inference 学减阶算子 `(A_r, B_r, C_r)`；对矩阵加**对称/正定约束**，再经对偶（伴随）得到接触力 `λ`。
  - 求解器：对偶系统是 **LCP**：`w = M_r λ + q ≥ 0 ⊥ λ ≥ 0`，用 Lemke 主元法解（因 `M_r` 保持 SPD，LCP 有唯一解）。
  - 接触/本构：节点对节点（matching mesh）接触约束以 Boolean 矩阵附加；本构被"推断"进减阶算子，无需显式模型。
  - 并行：离线最小二乘 + 约束优化，小规模；online 稠密小系统。
- 解决什么：不碰 FOM 矩阵、只用"无接触"数据就能得到带接触动力学的毫秒 ROM，且接触力由 LCP 给出（与 Newton 的互补/冲量视角天然一致）。
  关键公式：$\dot x_r = A_r x_r + B_r u,\ \ w = C_r x_r + q,\ \ 0\le w \perp \lambda \ge 0$。
- Newton 缺口对应：**缺口 1 + 缺口 4/5**（接触力直接以 LCP 求出，可作为 ADMM 的界面力替代）。
- 集成设想：作为 `SolverBase` 的"数据驱动"分支（`LcpRomSolver`）：state = 减阶坐标 `x_r`，接触由现有 `CollisionPipeline` 给 Boolean 约束矩阵 `C_r` 的行，然后每步解 LCP（Lemke，`n_c` 几十维 → 微秒级）。
  - 工作量：LCP 求解器（Lemke，Python）**4 pd**；约束优化式算子推断（含 SPD 约束）**8 pd**；快照生成/验证 **4 pd**。合计 **≈16 pd（3 人周）**。
- 风险：① 只支持 matching mesh 节点对节点接触，与 Newton 的三角面/SDF 接触不直接对应（需投影到"最可能接触节点集"，论文要求**先验已知最大接触节点集**）；② operator inference 的稳定性无保证（长 rollout 可能发散，需加稳定化/正则）；③ 代码许可 UNVERIFIED，可能不可商用；④ 依赖足够多的无接触快照 → 数据需求高。
- 证据等级：**C**（论文摘要读过；仓库仅确认可访问，内容不可读 → 标 UNVERIFIED）。

---

## 7. 横向对比（按"能否喂给 Newton"打分）

| 方法 | 期刊/年 | 代码+许可 | 降的是哪一层 | Newton 缺口 | 工作量 | 证据 |
|---|---|---|---|---|---|---|
| ECM / CECM | CMAME 2017 / 2023 | 有（Matlab，**无 LICENSE**） | 积分点（内力装配） | 1、3 | ≈9 pd | B |
| ECSW (libROM) | IJNME 2015 / CMAME 族 | 有（MIT+Apache-2.0，244★） | 单元（内力装配，能量守恒） | 1 | ≈12 pd | B |
| pyMOR DEIM/EIM | 软件 + 经典文献 | 有（BSD-2，353★，2026.2.0） | 非线性项 + 参数化算子 | 1 | ≈20 pd | B |
| HHR | IJNME 2018 – CM 2025 | **NO CODE** | 位移 + **接触乘子** | 1、4、5 | ≈36 pd | B |
| genericROM | Safran 软件 + 书章节 | 有（BSD-3，2★） | 全流程 + MFront 本构 | 1、3 | ≈14 pd | B |
| contact_opinf | Comput. Mech. 2026 | 有（许可 UNVERIFIED） | 接触动力学（LCP 对偶） | 1、4、5 | ≈16 pd | C |

**组合建议**：`ECM 选点（第 2 条）` 做内力层 + `HHR（第 1 条）` 做接触层 + `pyMOR（第 4 条）` 做参数化外壳 ≈ **65 pd（13 人周）**，即可得到一个"参数可扫、接触力物理、单步亚毫秒"的 ROM 后端。

---

## 8. 工作量与里程碑（人日）

| 阶段 | 内容 | 人日 |
|---|---|---|
| M0 | `RomSolverBase` 骨架：offline 快照采集、`Φ` 存储、online 切换开关、FOM 回退 | 5 |
| M1 | ECM 选点器 + Newton 装配层稀疏积分 | 9 |
| M2 | HHR：RID 构建 / 对偶基限制 / 鞍点 active-set / 接触点映射 | 36 |
| M3 | 参数化层（`μ = E, ν, 摩擦, 几何缩放`）+ 算子插值 | 8 |
| M4 | 与 MuJoCo 的 coupled ADMM 界面（力/位移残差一致性检查） | 5 |
| M5 | a posteriori 误差估计 + 自动回退 FOM（工业安全阀） | 5 |
| **合计** | | **68** |

注：M2 无参考代码，是唯一的高方差项；若只做"弹性体 + 单侧接触、node-to-node 小规模"，可压到 **20 pd** 出 MVP。

---

## 9. Top-3（按 工业收益 / 工作量 比）

1. **ECM / CECM 超降阶积分（第 2 条，≈9 pd，2 人周）**
   收益：直接砍掉 Newton 最大开销（内力 + 本构逐单元调用），压缩 2–3 个数量级；无需接触改动，风险最低；`α_g` 是物理积分权重，可审计、可写进标定报告。
   代价：自研 ~400 行 numpy；对 SPD 需每步检查。
2. **pyMOR 参数化 ROM 外壳（第 4 条，≈20 pd，4 人周）**
   收益：最快拿到一个"参数 → 毫秒评估"的 `SolverBase` 原型（同语言、BSD-2、活跃维护），参数化是 RL/MPC 的刚需（每 episode 换 E/摩擦）。
   代价：numpy 性能天花板，最终核心仍需 C++/CUDA 重写；Model 抽象与粒子范式有摩擦。
3. **HHR 接触降阶（第 1 条，≈36 pd，7 人周；MVP 20 pd）**
   收益：唯一能同时解决"接触 + 降阶"的方法，乘子保持牛顿量纲 → 与现有 `solref`/ADMM 界面零重标定；自带 Céa 型误差界，可做在线置信度。
   代价：无代码、inf-sup 富化需调参、接触斑移动时 RID 重建。**建议在 1、2 落地并跑通 ADMM 之后再做**。

**不推荐**：genericROM 当在线后端（依赖重、无 GPU、社区弱，只当离线工具链）；contact_opinf 现阶段（许可未明 + matching-mesh 限制）。

---

## 10. 未核实清单（UNVERIFIED）

- CECM 论文的卷号/DOI（只有 ScienceDirect PII `S004578252300676X`）与仓库 stars/最近提交（GitHub API 限流）。
- CECM 仓库**无 LICENSE 文件**（已实测 404）→ 默认视为"保留所有权利"，仅可读算法。
- pECSW（Computational Mechanics 73:1401, 2023）作者列表与 DOI（只拿到 ADS 摘要页）。
- contact_opinf 仓库的 README、license、语言构成（Anubis 反爬墙）。
- libROM 是否有 CUDA 后端（README 未列）。
- 单步 `0.1–0.5 ms` 的实时性结论为**工程推算**（k≈10–40、|S|≈50–200、单线程 CPU），未在 Newton 上实测。
