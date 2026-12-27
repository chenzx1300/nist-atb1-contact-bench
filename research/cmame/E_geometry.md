# E 族：几何保真 / IGA / trimmed NURBS / VEM / FE² / CAD→仿真链路

调研日：2026-12-12。预算执行：`web_search` 6/7，`web_extract` 2/4；仓库元数据（stars / 最后 push / license 首行）用 `ungh.cc` + `raw.githubusercontent.com` 直查，不占检索预算。
范围：CMAME / IJNME / Computational Mechanics / ACME / JCP / Computers & Structures 2022–2026；每条给代码仓 + license。

**先说结论（回答题面那个问题）**

1. **"只移植接触界面层"在数学上成立，且已有论文专门做这件事**——Das & Gautam, *CMAME* 2025 的 adaptive NURBS contact enrichment 就是"只在当前接触斑富集 NURBS 基"，不做全场 IGA。但它 **NO CODE**。
2. **工程上有可摘的界面层代码，但没有 drop-in 库**。最接近的两个：
   - **G+Smo**（C++，**MPL-2.0**，442★）的 contact 线（PR #743 `contact2`→`stable`，2025-01-03 合并）：GPTS（Gauss-point-to-surface）投影 + patch 间 contact 接口判定 + THB 局部细化，**这三块正好是"界面层"的全部内容**，可摘出来移植，不必带走 G+Smo 的装配器/求解器。
   - **PENGoLINS**（Python/LGPL-3.0）：penalty 只作用在**非匹配 patch 的交线/界面**上，是"界面层惩罚耦合"最干净的参考实现。
3. **上一轮 A 族标的 "2022–2026 IGA-contact 无公开代码" 可以撤销一半**：Karampatzakis et al., *Computers & Structures* 2024（齿轮接触，THB 自适应）明确写"方法实现在 G+Smo 框架内"，且 G+Smo 有 Zenodo 正式 release（10.5281/zenodo.15231873）。**但**：dev 主分支当前 1638 个文件里**没有任何 `contact` 路径**（实测 `git ls-tree` 等价列表），接触代码在 `contact2`/`stable` 分支线上——**具体文件名与是否随 v25.01.0 发布 = UNVERIFIED**，不能承诺 "clone 下来 CMake 一编就能算接触"。
4. **对 Newton 的正确姿势**：不要搬 IGA 求解器，只搬 **"接触界面样条化"**：三角网格保留做体/碰撞广播，接触层换成"NURBS/Bezier 面片 + Gauss 点投影 + penalty/ALM"。这是**界面层替换**，不是求解器替换，量级 3–4 人周，见 Top-3。

---

### E1. G+Smo 自适应 THB 样条等几何接触（Karampatzakis et al., Computers & Structures 2024）

- **论文**：C. Karampatzakis, A. Mantzaflaris, C. Provatidis, A. Mihailidis, *Adaptive isogeometric gear contact analysis: Geometry generation, truncated hierarchical B-Spline refinement and validation*, **Computers & Structures**, 2024-12，https://www.sciencedirect.com/science/article/pii/S0045794924002827 （PII 链接；DOI 未取，按 BRIEF 标 UNVERIFIED）。作者页确认期刊/年份：https://orcid.org/0009-0000-7562-2427 。前序会议版（含 GPTS 实现说明）：*Isogeometric contact analysis in G+Smo with preprocessing in ANSA*, BEFORE REALITY Conf., http://www.beta-cae.com/events/c9pdf/6D_2_Karampatzakis.pdf
- **代码**：https://github.com/gismo/gismo —— **MPL-2.0**（`LICENSE.txt` 首行实读 "Mozilla Public License Version 2.0"），**442★**，最后 push **2026-12-10**，C++/CMake；正式 release：**v25.01.0**, https://doi.org/10.5281/zenodo.15231873
  - 接触线合并记录：PR #743 "Contact 2"，作者 `ckarampa`，**branch `contact2` → `stable`**，126 commits，`filiatra` 于 **2025-01-03 approve/merge**，https://github.com/gismo/gismo/pull/743
- **模块拆解**
  - 几何/离散：`gsMultiPatch` + `gsMultiBasis`；NURBS/B-spline/**THB-spline（截断层次 B 样条）**，支持局部细化而**不改变几何**；`gsRationalTHBSplineBasis` 为该 PR 新增（有理 THB）。
  - 接触接口：`gsMultiPatch` 的 interface 可打 **`contact` 标签**；`matchInterface` / `repairInterface` **跳过** contact 接口（即：允许两侧不匹配、由接触而非连续性约束处理）；`gsXml` 导出时给 contact 接口写 label。
  - 窄相：**GPTS（Gauss point to surface）** 及其两个变体（Lu 2011, *CMAME* 200:726 的几何基础），即把从面 Gauss 点投影到主面样条片上求参数坐标与法向。
  - 求解：`gsAssembler`/`gsAssemble` 装配，active set + penalty（论文用无摩擦 + 齿轮对）。
  - 并行：`gsParallel`（OpenMP）+ `gsSolver`（Eigen/SuperLU/Pardiso 后端）。
- **解决什么**：CAD 的齿廓/倒角用样条精确表示，接触压力不再依赖线性分段法向；THB 让加密只发生在**当前啮合区**，DOF 数比均匀加密低一个量级。界面积分（GPTS 弱形式）：
  $\Pi_c=\tfrac12\,\epsilon\!\int_{\Gamma_c^{s}}\big[\bar g_N(\xi)\big]^2\,\mathrm d\Gamma,\qquad \bar g_N=\big(\mathbf x_s(\xi)-\mathbf x_m(\eta^\star)\big)\cdot\mathbf n_m(\eta^\star)$
  其中 $\eta^\star=\arg\min_{\eta}\|\mathbf x_s(\xi)-\mathbf x_m(\eta)\|$ 为最近点投影，$\epsilon$ 为罚参数。
- **Newton 缺口对应**：**#3（无 IGA/CAD 保真接触）**——这条是本族唯一直接命中该缺口的代码化方案。
- **集成设想**：只取三件东西，全部挂在 `CollisionPipeline` 与 `SolverBase` 之间：(i) GPTS 最近点投影（样条面片 → 参数坐标 + 法向 + 一阶/二阶导）；(ii) Bezier 提取后的面片基函数（把 NURBS 面片转成 Bernstein 局部支撑，等价于把"接触单元"当有限元装）；(iii) penalty/ALM 的界面残差与 Hessian。**工作量**：GPTS 投影 + KD 初值 3–4 人日；Bezier 提取/基函数求值 2–3 人日；界面残差/Hessian 装配 4–6 人日；接 Warp `SolverBase`（力空间/稀疏块）4–6 人日；Hertz + patch test + 倒角件验证 3–5 人日 → **3–4 人周**（2D 先行）/ **5–6 人周**（3D + 自接触）。
- **风险**：MPL-2.0 是**文件级 copyleft**——改 G+Smo 源文件必须开源该文件，**只抄算法重写则不受限**（法务按"独立实现"走）；THB 数据结构重（层次细化 + 截断），建议**只借 GPTS 与 Bezier 提取，不搬 THB**（用均匀加密 + 接触斑裁剪即可）；GPTS 在尖角/大滑移下最近点不唯一，需多初值 + 曲率判据；G+Smo 无 GPU。
- **证据等级**：**B+**（license/stars/push/PR 合并链/Zenodo release/会议 PDF 逐条实测；期刊全文未读，接触文件名未核实 → 局部 UNVERIFIED）

---

### E2. 自适应 NURBS 接触富集（Das & Gautam, CMAME 2025）— 最贴"只在接触界面富集"的方法，NO CODE

- **论文**：S. K. Das, S. S. Gautam, *A robust and efficient adaptive NURBS contact enrichment technique*, **CMAME**, 2025-08-27，https://doi.org/10.1016/j.cma.2025.118313 （预印本：https://ssrn.com/abstract=5175770 ，33 页）
- **代码**：**NO CODE**——检索未见作者仓库（IIT Guwahati）；SSRN/Elsevier 页无 code availability 声明 → **UNVERIFIED（可能只是未公开）**。
- **模块拆解**
  - 输入：已有 IGA 模型的**潜在接触面**（不需要全场重网格）。
  - 富集：按实时接触面积比例**只对实际接触区**做 knot insertion / order elevation，得到"contact-enriched element"；非接触区保持原样。
  - 判定：每个 load/time step 重新检测接触面 → 更新富集集合（因此接触斑移动会跟随）。
  - 求解：标准 Newton + active set（NTS/GPTS 式点对面），无新求解器。
- **解决什么**：均匀富集整条接触面是浪费；只在接触斑富集可在**同精度下把接触侧 DOF 降下来**，论文的关键定量结论是"**低阶自适应富集单元优于高阶均匀富集单元**"。富集后的接触面位移场：
  $\mathbf u_h(\xi)=\sum_{A\in\mathcal A_{\text{act}}} N_A^{\text{enr}}(\xi)\,\mathbf u_A,\qquad \mathcal A_{\text{act}}\subsetneq\mathcal A$
- **Newton 缺口对应**：#3（CAD 保真接触）+ 间接 #4（接触侧细化替代"提高 penalty 刚度"来压穿透/压振荡）。
- **集成设想**：**不需要 IGA 体**——把"富集"实现成**接触面上的局部高阶片**：三角网格照旧，接触候选区生成 Bernstein 片（degree 2–3），与三角面做 mortar/GPTS 投影；等效于"局部 hp 富集"。工作量：接触区检测 + 片生成 3–4 人日；片-三角耦合（约束/penalty）4–5 人日；验证 2–3 人日 → **2 人周**（叠在 E1 之上几乎免费，因为共用 GPTS 与 Bezier 求值）。
- **风险**：**无码、需按论文重实现**；富集集合每步变化 → 需 warm-start 且残差历史不连续（Newton 可能抖）；接触区频繁切换会引入"富集振荡"，论文靠 robust 判定压住，参数未公开细节。
- **证据等级**：**B**（DOI + 出版社/SSRN 摘要 + IITG 2025-26 出版物清单逐条核实；正文公式未读）

---

### E3. ScaleUntrim：trimmed NURBS → 水密多片样条（Wei & Wei, arXiv 2024）

- **论文**：Z. Wei, X. Wei, *Scalable Field-Aligned Reparameterization for Trimmed NURBS*, arXiv:2410.14318 (2024-10-18, cs.CG)，https://arxiv.org/abs/2410.14318 。**期刊口径**：只找到 arXiv 版，未见 CMAME/IJNME 正刊记录 → **venue UNVERIFIED**（作者组常投 CMAME，但不能据此推断）。
- **代码**：https://github.com/weixd07/ScaleUntrim —— **无 LICENSE 文件**（69 个文件全部实测，只有 `README.md`/`CMakeLists.txt`/`include`/`source`/`mergefit`），README 写 "copyright belongs to Prof. Xiaodong Wei's group at SJTU" → **许可 UNVERIFIED（默认全部权利保留，不可商用）**；**8★**，创建 2024-10-08，最后 push **2024-10-09**（基本停更），C++/CMake，Linux/Mac/Windows。
- **模块拆解**：`.stp/.igs` 输入 → OpenCASCADE/Gmsh 三角化 → **mesh repair**（重复点、点落边/面、大 gap）→ **QuadriFlow** 四边形网格（作者给它加了开曲面支持，用于薄壁/壳）→ **patch extraction + patch simplification**（删细长/微小片）→ 逐片 NURBS 拟合（片间自动 conforming）→ 输出 `.step` 水密多片 NURBS。后续可直接做 Bezier 提取进 IGA；壳分析用无结构样条（$C^1$）绕过片间 $C^0$。
- **解决什么**：CAD 的 trimming 造成"缝与叠"，是 CAD→仿真断链的根因；该流水线把 trimmed 模型重参数化成**水密、片间协调**的样条壳，误差由用户给容差控制（论文实测相对拟合误差约 $10^{-3}$）：
  $\min_{\mathbf P}\sum_{k}\big\|\mathbf S(\xi_k,\eta_k)-\mathbf x_k\big\|^2\ \ \text{s.t. 片间公共边控制点一致}$
- **Newton 缺口对应**：#3（CAD 保真）——但注意它是**离线几何预处理**，不改接触求解。
- **集成设想**：**放在 Newton 之前的资产管线**：STEP 件 → ScaleUntrim → 水密样条/或直接导出高精度三角面 + 法向 → 现有 SDF/凸包碰撞。工作量：编译 + STEP 批处理脚本 5–8 人日；与资产格式（USD/obj）对接 3–5 人日 → **2 人周**。**不推荐**让它进实时循环。
- **风险**：无 license → **法务红线，只能读算法不能商用**；拟合误差 $10^{-3}$ 对 mm 级公差/薄壁件偏大（论文自认这是主要限制，源于三角化+quad 网格）；停更（2024-10）；QuadriFlow 对开曲面是魔改版，可复现性待验。
- **证据等级**：**B**（arXiv 摘要 + README + 文件树实测；正文流程细节取自 arXiv HTML 摘要段）

---

### E4. IGAeasy：Python 的 trimmed THB/LR 样条壳核（Hollweck, 2026）— 最轻的可复用几何核

- **论文**：无期刊论文（仓库创建 2026-10-20）→ **UNVERIFIED（软件件，非论文件）**。仓库：https://github.com/christophhollweck/IGAeasy
- **代码**：**MIT**（`LICENSE` 实读 "MIT License, Copyright (c) 2026 Christoph Hollweck"），**1★**，创建 **2026-10-20**，最后 push **2026-10-29**，Python（`pyproject.toml` 可 pip 装），294 个文件，含 `tests/`、`docs/`。
- **模块拆解**（README 实读）
  - 样条：**LR-splines** 与 **THB-splines**（局部细化且保几何）。
  - 结构单元：linear membrane、**Reissner–Mindlin 壳**、**Kirchhoff–Love 壳**；二维流形（平面 + 三维嵌入曲面）。
  - **Trimming：支持由 trimming curve 定义的几何**（这就是"CAD 保真"的关键能力，且是 Python）。
  - 边界条件：强 Dirichlet + **penalty / Nitsche 弱施加**（Nitsche 是"界面弱耦合"的直接工具）。
  - 路线图明确写着未来加 **third-medium contact**（即目前**无接触**）。
- **解决什么**：给"薄壁/倒角/裁剪"类零件一个**纯 Python、可读、MIT** 的样条壳核，用来快速验证"界面层样条化"到底值不值得做，而不必先啃 G+Smo。
- **Newton 缺口对应**：#3（CAD 保真，壳/薄壁优先）。
- **集成设想**：两条用法——(a) **原型/对照**：用它在 trimmed 件上算接触前的变形/法向场，量化"三角网格 vs 样条"的法向误差；(b) **抽取**：把它的 trimming + 基函数求值（几百行 Python）翻成 Warp kernel。工作量：跑通 + 与 Newton trimesh 结果对比 4–6 人日；抽 trimming/求值到 C++/CUDA 5–8 人日 → **2 人周**。
- **风险**：**1★、10 天龄、单人维护** → 不能作为生产依赖（只能当参考实现/教学码）；无接触、无接触搜索；Python 性能不足以进实时循环。
- **证据等级**：**B**（README + LICENSE + 文件树实测）

---

### E5. VEM（虚拟单元法）：多面体/裁剪单元 + penalty 接触（VEMpiezo, IJNME 2025；VEMLab/Veamy 为对照）

- **论文**：*Virtual Element Method for Piezoelasticity*, **IJNME**, https://doi.org/10.1002/nme.70191 （Wiley，2025；含 2D penalty 接触，作者提供 Matlab 代码）。**期刊口径**：IJNME 在清单内 ✔。
- **代码**：
  - https://github.com/Qinxiaoye/VEMpiezo —— **无 LICENSE 文件**（19 个文件实测，纯 `.m` + README）→ **许可 UNVERIFIED**；**4★**，创建 2025-04-29，最后 push **2025-08-30**，MATLAB。
  - 对照：https://github.com/CAMLAB-UChile/vemlab —— **GPL-3.0**（`LICENSE` 实读），**41★**，最后 push **2024-05-21**，MATLAB，2D 线弹性 + Poisson，$k=1$。
  - 对照：https://github.com/cemcen/Veamy —— **21★**，最后 push **2019-06-18**（已死），C++，2D 线弹性。
  - 新件：**PoliVEM**（C++17 核 + Python 接口，弹性/轴对称/有限变形超弹），https://arxiv.org/html/2609.35878 —— 有论文但**未见公开仓库**，UNVERIFIED。
- **模块拆解**（VEM 通用结构）
  - 网格：任意**多边形/多面体**（Voronoi、裁剪单元、含 hanging node 的过渡单元）。
  - 空间：$\mathbf V_h^k=\{\mathbf v\in[H^1]^d:\ \mathbf v|_E\in\mathbb P_k(E),\ \Delta\mathbf v=0\}$，边界 DOF 取顶点值，内部矩 DOF 由投影定。
  - 算子：$L^2$ 投影 $\Pi_k^\nabla$ 给一致性项，稳定项 $S^E$ 补核；刚度 $\mathbf K^E=\big(\Pi_k^\nabla\big)^\top\mathbb D\Pi_k^\nabla+S^E$。
  - 接触：**penalty**（VEMpiezo，2D），无 ALM、无 mortar。
- **解决什么**：在**不规则/裁剪/多面体**网格上仍保 $C^0$ 协调与一阶精确，天然适配"单元被几何裁掉一半"的场合；对 Newton 的意义是"**不必为接触重划网格**"这个思路，而不是 VEM 本身。
- **Newton 缺口对应**：#3 的**弱映射**（裁剪单元/薄壁特征），不解决接触斑或部分滑移。
- **集成设想**：**不建议接入**。Newton 无体网格求解器（MPM/VBD/XPBD 都是无网格或粒子），VEM 的收益（多面体单元）在这里没有载体。唯一可借的是**"裁剪单元用投影+稳定项"的处理方式**——如果未来做 CAD 壳的体壳耦合可参考。工作量：**1–2 人周（仅阅读+评估，不落地）**。
- **风险**：VEMpiezo 无 license 且只 2D、只 penalty；VEMLab GPL-3.0 会传染；Veamy 已停 6 年；VEM 稳定项参数（$\gamma$、$S^E$ 取法）经验性强，跨问题迁移差。
- **证据等级**：**B**（DOI/摘要 + 三仓 license/stars/push 实测 + PoliVEM 综述段对 VEM 生态的横向对比）

---

### E6. FE² 两级均质化：micmacsfenics（Rocha et al., JCP 2023）

- **论文**：F. Rocha, S. Deparis, P. Antolin, A. Buffa, *DeepBND: A machine learning approach to enhance multiscale solid mechanics*, **JCP**, 2023, https://doi.org/10.1016/j.jcp.2023.111996 （该库的引用文献，仓库 README 明示）。**期刊口径**：JCP 在清单内 ✔（注：论文主题是 ML 加速边界条件，FE² 框架本身在仓库里）。
- **代码**：https://github.com/felipefr/micmacsfenics —— **MIT**（`LICENSE` 实读 "Copyright (c) 2020-2024 Felipe Rocha"），**27★**，最后 push **2026-02-20**，默认分支 `micmacsfenicsx`（FEniCSx 0.10 重构中，legacy 版在 `fenics_legacy` 分支），Python。
- **模块拆解**
  - 宏观：FEniCSx 解宏观 BVP，每个宏观积分点**本地解一个微 BVP**（`src/` 内 macro/micro 两级）。
  - 微 BVP 边界条件：**periodic**（`dolfinx_mpc`）、**minimal constraint**（arXiv 对应 IJSS 2023, doi 10.1016/j.ijsolstr.2023.112494）、uniform Dirichlet。
  - 本构：可插拔（`fetricks` 子集 + `dolfinx_materials` 处理非弹性）。
  - 并行：MPI（每 rank 一组微问题，天然 embarassingly parallel）。
- **解决什么**：宏观本构由微结构**在线求**，不必猜 Effective 模量：
  $\bar{\mathbb C}=\frac{1}{|\Omega_\mu|}\int_{\Omega_\mu}\mathbb C\big(\mathbb I+\nabla\mathbf w\big)\,\mathrm dV,\qquad \nabla\!\cdot\!\big(\mathbb C:(\nabla\mathbf w+\mathbb I)\big)=\mathbf 0$
- **Newton 缺口对应**：#3 的**邻域**（材料层面保真，不是接触）；对 Newton 的价值是**离线标定**（给 MPM 的 Drucker–Prager 参数、给 shape_material_ke/kd 找物理值），而不是在线耦合。
- **集成设想**：离线流水线：微结构 CT/DEM 包 → micmacsfenics 算 $\bar{\mathbb C}(p,\phi)$ 表 → 拟合 Newton 的 $E(\phi),K(\phi)$ 或 ROM 表。工作量：跑通 + 参数扫描脚本 5–8 人日；接 Newton 参数标定 3–5 人日 → **2–3 人周**。**实时在线 FE² 不可行**（每积分点一个 BVP）。
- **风险**：FEniCSx 0.10 重构未完成（README 自认 "not fully functional"，需回退 `fenics_legacy`）；FE² 计算量随宏观 DOF×微观 DOF 爆炸；周期边界假设对薄壁/表面件不成立。
- **证据等级**：**B**（README + LICENSE + 分支/文件树实测；论文只读引用信息）

---

### 附：可直接复用的开源几何核（license 实测）

| 库 | license | ★ | 最后 push | 与"接触界面层"的关系 |
|---|---|---|---|---|
| **G+Smo** https://github.com/gismo/gismo | **MPL-2.0** | 442 | 2026-12-10 | 有 GPTS/contact 线（`contact2`→`stable`），**唯一同时有样条几何 + 接触的 C++ 库** |
| **MFEM** https://github.com/mfem/mfem | **BSD-3-Clause** | 2316 | 2026-12-10 | 样条/NURBS + 有限元混合，GPU 就绪，**无接触**（要自建） |
| **deal.II** https://github.com/dealii/dealii | **LGPL-2.1** | 1770 | 2026-12-11 | 有 IGA(NURBS) + mortar + 接触框架，但重、C++ 模板深 |
| **Nutils** https://github.com/Nutils/nutils | **MIT** | 103 | 2026-11-23 | 纯 Python 弱形式 + 样条，**适合做界面层原型** |
| **IGAeasy** https://github.com/christophhollweck/IGAeasy | **MIT** | 1 | 2026-10-29 | Python trimmed THB/LR 壳，最轻 |
| IGA 码清单 https://github.com/sthavishtha/list-iga-codes | — | — | — | 无接触模块（与 A 族结论一致） |

---

## Top-3 推荐（工业收益 / 工作量）

| 排名 | 方法 | 工作量 | 工业收益 | 收益/工作量 | 理由 |
|---|---|---|---|---|---|
| **1** | **E1 G+Smo GPTS 界面层（自研轻量版）** | **3–4 人周**（2D）/ 5–6（3D） | 高 | ★★★★★ | 本族**唯一同时具备**"样条精确几何 + 公开代码 + penalty/ALM 可用"的组合；只摘 **GPTS 投影 + Bezier 提取 + 界面残差** 三块（算法重写即规避 MPL 文件级 copyleft），不动求解器架构；直接补缺口 #3（倒角/薄壁/公差件） |
| **2** | **E2 Das & Gautam 自适应接触富集（叠在 #1 上）** | **+2 人周** | 高 | ★★★★☆ | 论文核心结论（"低阶自适应富集 > 高阶均匀富集"）正好对上 Newton 的算力约束：只在接触斑花钱。**无码**，但只改"富集集合的判定 + 局部片生成"，与 #1 共用全部基础设施 |
| **3** | **E4 IGAeasy（MIT，Python trimmed 壳）** | **2 人周** | 中 | ★★★☆☆ | MIT、纯 Python、**支持 trimming**，是先做**量化实验**（三角 vs 样条的法向/压力误差）最便宜的入口；不适合生产（1★/10 天龄），定位为原型与抽取源 |

**补充**：E3 ScaleUntrim 只在"有大量 STEP 资产、需要离线水密化"时值得做，且**无 license → 只能读不能商用**，优先级排在 Top-3 之后。E5 VEM / E6 FE² 对 Newton 是"读思路"而非"接代码"。

## 未覆盖 / 待下一轮

- **G+Smo contact 的确切文件路径与 release 内容**：dev 分支 1638 个文件无 `contact` 路径，`contact2`/`stable` 分支已不在远端（实测 `git ls-remote` 无法确认），Zenodo v25.01.0 tarball 未下载核对 → **UNVERIFIED**。下一轮：下 Zenodo tarball，`grep -ri contact` 定位，再决定"摘算法"还是"直接链接库"。
- **NEFEM / NURBS-enhanced FEM**（内部任意 FE 网格 + 边界精确 NURBS）是本族**最贴近"只改边界"**的路线（Sevilla/Huerta 系），本轮检索预算已尽，未取到可核实的代码仓 → **未收录，建议下一轮专攻**（预期与 E1 的 GPTS 层高度互补）。
- **trimmed IGA 的直接接触**（不做水密化，直接在裁剪面上积分）：只在综述里见到（de Lorenzis et al. 的 IGA-contact 三分类：collocation / GPTS / mortar），2022–2026 未见带码实现 → UNVERIFIED。
- **VEM 与接触的顶刊+代码组合**：仅 VEMpiezo（IJNME 2025, 2D penalty, 无 license）；CMAME 2022–2026 的 VEM-contact 未检索到公开代码。
