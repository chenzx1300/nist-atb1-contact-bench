# D 材料本构：J2 / 损伤-相场 / 近场动力学 / 晶体塑性（可微实现与标定）

调研范围：2022–2026 年 CMAME / IJNME / Comput. Mech. 为主，必须有公开代码仓。
数据核验时间：2026-12-12。Star / license / 最近 push 均取自 GitHub REST API（`api.github.com/repos/<owner>/<repo>`）。
证据等级：A=论文全文+源码；B=摘要/README/文档；C=仅搜索片段（UNVERIFIED）。

**本域面对的 Newton 缺口：主要是缺口 3（无金属塑性/损伤/相场），其次是缺口 2（MPM 本构不可标定）。**
Newton 现有 MPM 的 Drucker-Prager 是"一步式"应力截断，没有返回映射、没有硬化变量、没有一致切线；
VBD 也没有塑性局部步。所以 D 域的移植不是"接一个新求解器"，而是**在 `wp.func` 层增加材料点状态机 + 一致切线**。

---

## 0. 结论先行（一句话版）

能直接落地的只有三件事：①手写 J2 返回映射（3 人日量级，SymPolyNN 供 `σ_y(ε̄p)` 的显式形式）；
②把 PhAST 的"可微相场 + 隐式微分反标定"思路搬到 Warp（4–6 人周）；③用 SymPolyNN 离线标定，产出**可粘贴的数学表达式**而不是神经网络权重。
PhaseFieldX / Peridynamics.jl 是参考实现与验证基准，不建议整包移植（FEniCSx/DLPack 与 Warp 不同栈，Julia 包无法嵌进 C++/CUDA 图）。

---

## 1. PhAST：可微、matrix-free 的相场断裂有限元（PyTorch）

### PhAST（A. Ani et al., CMAME 2026，卷 464, art. 119547）
- 论文：*PhAST: A differentiable, matrix-free finite-element solver for dynamic phase-field fracture: Formulation, benchmarks, and inverse analysis*，
  DOI https://doi.org/10.1016/j.cma.2026.119547 ，预印本 https://arxiv.org/pdf/2606.23458v1
  （bibtex 年份写 2027、卷 464；GitHub README 徽章写 CMAME-119547，仓库创建 2026-06-10）
- 代码：https://github.com/CEMS-Lab/PhAST — **MIT**，11 stars，最近 push 2026-11-25，Python（PyTorch）
- 模块拆解：
  - 输入：Gmsh/结构化网格 → 单元张量（`(n_elem, n_qp, ...)`）；平面应变/平面应力；AT1 与 AT2 两种 Ambrosio–Tortorelli 模型。
  - 离散：FEM，但**不组装全局刚度矩阵**——每个单元的算子写成 element-wise 张量收缩，用 scatter-add 累加内力。
  - 求解器：显式动力学（力学）+ 内部 AT2 损伤用 matrix-free CG；CG 的梯度用**自定义 backward（隐式微分/伴随）**，不存迭代历史（constant memory）。
  - 本构/损伤：谱分解（spectral split）或 volumetric–deviatoric split 的 `ψ⁺/ψ⁻`；历史变量 `H = max ψ⁺` 保证不可逆。
  - 并行：纯 PyTorch op → CPU/CUDA 同一份代码，单 A100 到 $10^6$ 节点级；无手写 CUDA kernel，可选 Inductor 编译。
- 解决什么：让相场断裂**可微**，从而对 `Gc`、`ℓ`、初始缺陷场做梯度反演，而不是试错。
  能量泛函（AT2，谱分解）：
  $\psi = (1-d)^2\psi^+ + \psi^- + G_c\left(\dfrac{d^2}{2\ell} + \dfrac{\ell}{2}|\nabla d|^2\right)$，
  强形式 $G_c\ell\,\Delta d - \left(G_c/\ell + 2H\right)d = -2H$（含历史变量 $H$）。
- Newton 缺口对应：**3**（无损伤/相场），并为缺口 4 的"参数非物理"提供标定范式。
- 集成设想：不接 `CollisionPipeline`，接 **Model + 一个标量场求解器**。Warp 侧对应物：
  `wp.func` 计算 `ψ⁺` 与退化应力 `g(d)= (1-d)^2`；损伤场走 Newton 现成 CG/`SolverBase`（VBD 的 local-global 或 MPM 的 grid 层）。
  可微性在 Warp 里用 `wp.Tape` 对 `Gc, ℓ` 求导（比 PyTorch autograd 更省显存，因为只需一阶伴随）。
  工作量：**4–6 人周**（详见 §7 拆解表）。
- 风险：显式动力学要求很小时步（损伤局部化后 CFL 恶化）；spectral split 需要 3×3 对称特征分解，Warp 里要写闭式解或迭代；
  PyTorch 的 scatter-add 与 Warp 的 `wp.atomic_add` 语义不同，热点会退化；MIT 许可无阻塞。
- 证据等级：**B**（读了 arXiv 摘要页正文片段 + README + 能力矩阵页；未读源码，未跑）

---

## 2. PhaseFieldX：AT1/AT2 相场断裂/疲劳的参考实现（FEniCSx）

### PhaseFieldX（M. Castillón, JOSS 2025）
- 论文：*PhaseFieldX: An Open-Source Framework for Advanced Phase-Field Simulations*，JOSS，DOI https://doi.org/10.21105/joss.07307
  ⚠ **期刊不在 Brief 清单内**（JOSS 是软件期刊），但它是本域唯一"公式齐全 + 文档齐全"的开源参考实现，故保留并标注。
- 代码：https://github.com/CastillonMiguel/phasefieldx — **MIT**，79 stars，最近 push 2026-10-15，Python（FEniCSx/dolfinx 0.11），PyPI 可装，v0.4.0（Zenodo 10.5281/zenodo.22125358）
- 模块拆解：
  - 输入：Gmsh 网格 + YAML/Python 参数（E, ν, Gc, ℓ, 退化函数, 分解方式）。
  - 离散：FEM（FEniCSx），位移 + 损伤两个函数空间。
  - 求解器：**staggered（交替）** 与 **monolithic**；v0.4.0 新增 penalty-based 求解路径（用罚函数替代增广拉格朗日处理不可逆约束）。
  - 本构/损伤：四种构建块的组合——裂纹面密度泛函、弹性能分解（spectral / volumetric-deviatoric）、退化函数（quadratic/cubic）、不可逆（history / penalty）。
  - 并行：MPI（dolfinx 原生）。
- 解决什么：把"相场断裂该选哪套公式"变成可对照的 4×组合实验台，直接给出可抄的弱形式。
  裂纹面密度：$\gamma(d) = \dfrac{1}{2\ell}d^2 + \dfrac{\ell}{2}|\nabla d|^2$（AT2）；
  疲劳项（Castillón 的 $\bar\alpha$ 累积）把循环载荷折成等效驱动力。
- Newton 缺口对应：**3**。
- 集成设想：**只取其弱形式与求解策略，不取代码**（FEniCSx 的 UFL 与 Warp 无交集）。
  具体移植物：①`g(d)` 与 `ψ⁺/ψ⁻` 的闭式；②penalty 与 history 两种不可逆实现的选择依据（history 便宜、penalty 更准）；
  ③staggered 的收敛判据。工作量：读+改写进 Warp ≈ **3–5 人日**（若只要公式与单元测试）。
- 风险：dolfinx 依赖重（conda 环境 + MPI），只能当"离线金标准"跑 2D 基准来测 Warp 实现；
  疲劳模型参数（$\bar\alpha$ 的演化律）论文里有多套，需自行选定；MIT 许可。
- 证据等级：**B**（README + readthedocs 理论页片段）

---

## 3. SymPolyNN：可解释弹塑性模型发现（CMAME 2024）

### SymPolyNN（B. Bahmani, H.S. Suh, W.C. Sun, CMAME 2024）
- 论文：*Discovering interpretable elastoplasticity models via the neural polynomial method enabled symbolic regressions*，
  CMAME 422:116827，DOI https://doi.org/10.1016/j.cma.2024.116827 ，arXiv https://arxiv.org/html/2307.13149v4
- 代码：https://github.com/bbhm-90/SymPolyNN — **MIT**，6 stars，最近 push 2024-02-11（已停更，Python/TeX）
  作者组页面：https://www.poromechanics.org/software--data.html
- 模块拆解：
  - 输入：屈服面点云 $(\boldsymbol\sigma, \bar\varepsilon^p) \mapsto \phi$（可由 J2/Drucker-Prager/Mohr-Coulomb 解析生成，也可由实验/CPFEM 生成）。
  - 离散：不是空间离散，是**特征空间**离散——$D$ 个单变量小网络 $f_i(x_i)$ 构成基，再加二次交互项（Quadratic Neural Model, QNM）：
    $\varphi(\mathbf x) = \sum_i w_i f_i(x_i) + \sum_{i}\sum_{j\ge i}\hat w_{ij} f_i(x_i) f_j(x_j)$。
  - 求解器：最小二乘 + 稀疏正则（L1 组稀疏选基）。
  - 本构：后处理把每个 $f_i$ 做**一维符号回归**（把 NP-hard 的高维 SR 拆成 $D$ 个一维问题）→ 得到人可读的闭式屈服/硬化律。
  - 并行：单机；训练成本分钟级（小网络）。
- 解决什么：从数据里"发现"屈服面与硬化律的**数学表达式**，而不是黑箱网络——表达式可直接写进任意语言的求解器、可做凸性/对称性自动推理。
  关键公式（J2 族复原目标）：$f = \|\mathbf s\| - \sqrt{2/3}\,\sigma_y(\bar\varepsilon^p)$，
  $\sigma_y = \sigma_{y0} + H\bar\varepsilon^p$（线性）或 Voce $\sigma_y = \sigma_\infty - (\sigma_\infty-\sigma_{y0})e^{-\delta\bar\varepsilon^p}$。
- Newton 缺口对应：**3**（提供屈服面）+ **4**（提供"从实验反推参数"的标定管线）。
- 集成设想：**离线工具，不进运行时**。流程：Newton MPM 跑冲压工况 → 采 $(F, \sigma)$ → SymPolyNN 拟合 `σ_y(ε̄p)`/各向异性 Hill48 参数 →
  产出闭式 → 手写进 `wp.func`（10 行）。工作量：环境+跑通 2 人日、数据生成 2 人日、训练/SR 3 人日、移植+验证 3 人日 ≈ **10 人日（2 人周）**。
- 风险：一维 SR 假设可加可分（$f_i$ 只依赖单分量），对强耦合各向异性（如 Hill48 的 $\sigma_{11}\sigma_{22}$ 交叉项）需靠二次交互项补，可能漏项；
  仓库已 2 年未更新、依赖旧版 PySR/Torch，环境要钉版本；只有 6 stars，无人维护 → **当论文方法用，不当库用**。
- 证据等级：**B**（arXiv 正文片段含 QNM 公式与 SR 拆分描述 + 仓库 metadata）

---

## 4. JAX-FEM：可微 FEM + AD 一致切线（J2/晶体塑性示例）

### JAX-FEM（T. Xue et al., Comput. Phys. Commun. 2023）
- 论文：*JAX-FEM: A differentiable GPU-accelerated 3D finite element solver for automatic inverse design and mechanistic data science*，
  Comput. Phys. Commun. 291:108802（**DOI UNVERIFIED**，本次预算内未取到 DOI 页；仓库与文档见下）
- 代码：https://github.com/deepmodeling/jax-fem — **GPL-3.0**，798 stars，最近 push 2026-12-04，Python
- 模块拆解：
  - 输入：Gmsh 网格；单元类型 2D quad/tri、3D hex/tet，一/二阶。
  - 离散：FEM，JAX `jit`/`vmap` 的数组编程；PETSc 做线性求解后端。
  - 求解器：Newton–Raphson，**切线由 `jax.jacfwd` 对材料点应力函数自动求导**（"Automatic Constitutive Laws"）。
  - 本构：超弹性、热、**晶体塑性（Kalidindi 硬化）示例**；README 的 feature 列表未列 J2 plasticity → **UNVERIFIED**（其 `applications/` 下有塑性算例的说法本次未能核实，GitHub API 被限流）。
  - 并行：GPU（JAX）。
- 解决什么：**不需要手推一致切线**。对 $\boldsymbol\sigma = \hat{\boldsymbol\sigma}(\boldsymbol\varepsilon, \text{state})$ 用 AD 得 $\mathbb C = \partial\boldsymbol\sigma/\partial\boldsymbol\varepsilon$，
  这是 Warp 里最容易被低估的一块工作量（解析切线写错 → Newton 二次收敛丢失）。
  J2 返回映射本体：$\mathbf s^{tr} = 2\mu\,\mathrm{dev}\boldsymbol\varepsilon^{tr}$，
  $f = \|\mathbf s^{tr}\| - \sqrt{2/3}\sigma_y(\bar\varepsilon^p_n)$，
  $\Delta\gamma = \dfrac{f}{2\mu + \tfrac{2}{3}H}$，$\mathbf s = \left(1 - \dfrac{2\mu\Delta\gamma}{\|\mathbf s^{tr}\|}\right)\mathbf s^{tr}$。
- Newton 缺口对应：**3**。
- 集成设想：**只参考算法，不复制代码**（GPL-3.0 与 Newton 的宽松许可不兼容，链接即传染）。
  可借鉴两点：①`wp.Tape` + `wp.grad` 对材料点函数求一致切线（Warp 原生支持，比手推快）；
  ②"材料点函数纯函数化"（state in → stress, state out），这正好是 Warp kernel 的写法。工作量：**1–2 人日**（验证 Warp AD 切线能否稳定 Newton 迭代）。
- 风险：GPL-3.0 **许可证红线**；JAX 的 AD 对含 `if`（屈服分支）的返回映射会走"分支不可微"，Warp 里同样问题——需要用 `wp.where`/平滑化处理；
  `applications/` 与主干版本耦合，随 JAX-FEM 升级会 break。
- 证据等级：**B**（README 全文）

---

## 5. JAX-CPFEM：可微 GPU 晶体塑性 + AD 参数标定（npj Comput. Mater. 2025）

### JAX-CPFEM（Z. Chen? et al., npj Computational Materials 2025）
- 论文：*Efficient GPU-computing simulation platform JAX-CPFEM for differentiable crystal plasticity finite element method*，
  DOI https://doi.org/10.1038/s41524-025-01528-2 （**期刊不在 Brief 清单**，属 Nature 系计算材料）；
  配套标定论文 DOI https://doi.org/10.1115/1.4070536
- 代码：https://github.com/SuperkakaSCU/JAX-CPFEM — **无 license 文件（API 返回 `license: null`）**，94 stars，最近 push 2026-11-21，Python（依赖 JAX-FEM，故实际受 GPL-3.0 约束）
- 模块拆解：
  - 输入：EBSD 派生的多晶 RVE（体素/网格 + 取向），单晶铜/钽、304 钢、DP 钢算例。
  - 离散：CPFEM，基于 JAX-FEM。
  - 求解器：Newton + AD 雅可比；标定用**多目标梯度优化**（AD 灵敏度）。
  - 本构：晶体塑性（滑移系 + Kalidindi 硬化），单晶/多晶。
  - 并行：GPU。
- 解决什么：**材料参数的梯度标定**——把 EBSD 微结构 + 宏观曲线 → 反推滑移系硬化参数，且灵敏度来自 AD 而非有限差分（省 $2N$ 次正演）。
  晶体塑性流动：$\dot\gamma^\alpha = \dot\gamma_0\left|\dfrac{\tau^\alpha}{g^\alpha}\right|^{1/m}\mathrm{sgn}(\tau^\alpha)$，
  硬化 $\dot g^\alpha = \sum_\beta h_{\alpha\beta}|\dot\gamma^\beta|$（Kalidindi 自/潜硬化矩阵）。
- Newton 缺口对应：**3**（各向异性/晶粒尺度，超出冲压钣金需求）+ **4**（标定方法论可直接复用）。
- 集成设想：**不建议移植 CPFEM 本体**（10 万级滑移系迭代，Warp 不是为隐式滑移迭代设计的）。
  只取"AD 灵敏度做参数标定"这一条，把 Newton 的 MPM 当成可微正演，标 `σ_y0, H, E, ν`。工作量：**5 人日**（搭一条 AD 标定脚本）。
- 风险：无 license → 法律上不可用（默认 all rights reserved）；单晶 CP 在钣金回弹场景收益远低于 J2+各向异性屈服（Hill48/Yld2000）；
  仓库 47 commits、单人维护。
- 证据等级：**B**（README 全文 + 引用 DOI 列表）

---

## 6. Peridynamics.jl：键基近场动力学的 HPC 参考实现

### Peridynamics.jl（K. Partmann, M. Dienst, K. Weinberg, JuliaCon Proc. 2024）
- 论文：*Simulation of fracture and damage with Peridynamics.jl*，Proc. JuliaCon Conf. 6:165，
  DOI https://doi.org/10.21105/jcon.00165 （**期刊不在 Brief 清单**）
- 代码：https://github.com/kaipartmann/Peridynamics.jl — **MIT**，101 stars，最近 push 2026-12-07（活跃），Julia；文档 https://kaipartmann.github.io/Peridynamics.jl/
- 模块拆解：
  - 输入：点云/体素网格 + 键（bond）邻域搜索；多材料模型。
  - 离散：无网格（PD 键），动态与准静态。
  - 求解器：显式/准静态；多体接触。
  - 本构：键基/常规态基 PD，键力 $f = c\,s\,(1-d_{bond})$，损伤 $d = 1 - V_{failed}/V_0$。
  - 并行：MPI + 多线程。
- 解决什么：**无需裂纹追踪的损伤/断裂**，且天然支持"键断裂"的离散损伤变量——比相场便宜一个数量级（无额外标量场求解）。
  键伸长 $s = \dfrac{\|\boldsymbol\xi + \boldsymbol\eta\| - \|\boldsymbol\xi\|}{\|\boldsymbol\xi\|}$，临界伸长 $s_0 = \sqrt{5G_c/(6\mu\pi\delta)}$（键基，3D）。
- Newton 缺口对应：**3**（损伤/开裂），且与 MPM 的"粒子邻域"结构天然同构。
- 集成设想：不移植 PD 求解器，而是**在 MPM 的粒子邻域上叠加一个键损伤变量**（MPM 已有 neighbor search 与 `wp.atomic_add`）：
  仅当需要"钣金撕裂/连接器端子断裂"时启用。工作量：**8–12 人日**（邻域键初始化 3、键力与断裂准则 3、与 MPM 应力耦合 3、验证 3）。
- 风险：键基 PD 的 Poisson 比固定为 1/4（需态基修正）；Julia 生态无法嵌入 Newton（只能当基准）；
  与 MPM 叠加会出现"双重损伤"（PD 键断裂 + 本构软化），需谨慎只选其一；MIT 许可。
- 证据等级：**B**（README 全文；键力/临界伸长公式为教科书通式，**未逐字核对本文**）

---

## 7. 工作量汇总与移植顺序

| 移植物 | 目标层 | 人日 | 依据 |
|---|---|---|---|
| J2 小应变返回映射 + 各向同性硬化（`wp.func`） | MPM 粒子本构 / VBD 局部步 | 3 | 公式闭式，无外部依赖 |
| 有限应变版本（`F` 驱动，log-strain 或 Simo 算法） | 同上 | 4 | 冲压是大变形，必需 |
| 一致切线（`wp.Tape` AD，含屈服分支平滑） | 隐式求解器 | 3 | 借 JAX-FEM 思路 |
| MPM/VBD 状态数组（`εp, ε̄p, H`）+ 重置逻辑 | Model / State | 4 | Newton 现无 state 容器 |
| 单元测试 vs 解析解（单轴/纯剪/循环/回弹） | test/ | 3 | 必须，否则切线错看不出来 |
| **J2 小计** | | **17（≈3.5 人周）** | |
| 相场损伤：标量场 + Laplacian（grid/particle） | Model + CG | 5 | 借 PhAST 的 scatter-add |
| staggered 求解循环 + 收敛判据 | SolverBase | 5 | 借 PhaseFieldX |
| `ψ⁺/ψ⁻` 谱分解 + 历史变量 `H` | `wp.func` | 5 | PhAST/PhaseFieldX |
| 可微化（对 `Gc, ℓ` 的伴随 + 一次反演算例） | `wp.Tape` | 4 | PhAST 的核心贡献 |
| SENT/三点弯基准对标 | test/ | 4 | 用 PhaseFieldX 当金标准 |
| **相场小计** | | **23（≈5 人周）** | |
| SymPolyNN 离线标定管线（数据→SR→闭式→`wp.func`） | 工具链（不进运行时） | 10 | §3 |
| PD 键损伤叠加到 MPM 邻域 | MPM 扩展 | 8–12 | §6，可选 |

建议顺序：**J2 返回映射（3.5 人周）→ SymPolyNN 标定（2 人周）→ 相场（5 人周）→ PD 键损伤（可选）**。
理由：冲压/压装/过盈配合的 90% 工业价值在"塑性 + 回弹"，相场只服务"撕裂/失效"这一类工况；
先做 J2 能让 Newton 在现有 MPM/VBD 上跑通真实金属件，风险最低、可验证性最强（解析解就在手边）。

---

## 8. Top-3（按 工业收益 / 工作量 比）

1. **J2 返回映射 + AD 一致切线**（自写 `wp.func`，公式取自任何教科书 + JAX-FEM 的 AD 切线思路，`σ_y(ε̄p)` 由 SymPolyNN 识别）
   —— 3.5 人周，直接解锁冲压/压装/过盈/连接器/回弹；验收标准明确（单轴、纯剪、循环滞回、回弹角误差 < 5%）。**收益/工作量最高。**
2. **SymPolyNN 标定管线**（离线）
   —— 2 人周，产出的是"可粘贴的闭式表达式"而非权重，天然适配 Warp（无推理开销、可读、可做凸性检查）；
   MIT 许可无阻塞；风险是仓库停更、依赖需钉版本。**杠杆最高（10 人日换一条可复用的标定链）。**
3. **可微相场损伤（PhAST 式）**
   —— 5 人周，唯一能让 `Gc/ℓ` 被梯度标定而不是试错的路径，且 matrix-free + scatter-add 的写法与 Warp 的 `atomic_add` 同构；
   代价是要引入第二个标量场求解与 CFL 约束。**收益高但工作量是前两项之和。**

> 备选/不建议整包移植：PhaseFieldX（FEniCSx 栈不通，仅作公式与 2D 金标准）、Peridynamics.jl（Julia，仅作 PD 基准）、
> JAX-CPFEM（无 license）、JAX-FEM（GPL-3.0，仅参考算法）。

---

## 9. 未核实清单（UNVERIFIED）

- JAX-FEM 的 `applications/` 是否含**小应变 J2 塑性**算例：README feature 列表只写 hyperelasticity，本次 GitHub API 限流未能列目录。**UNVERIFIED**
- JAX-FEM 论文 DOI（`10.1016/j.cpc.2023.108802` 为记忆值，未取到出版页）。**UNVERIFIED**
- SymPolyNN 是否支持 Hill48 类各向异性屈服（只有交叉项 $\hat w_{ij}f_if_j$，未在论文摘要中找到各向异性算例）。**UNVERIFIED**
- PhAST 的 3D 路径成熟度：README 写"beta 3D periodic voxel models"，仅 2D 有论文基准。**B（README 明示，非论文验证）**
- Peridynamics.jl 键基临界伸长公式的系数（$5G_c/6\mu\pi\delta$）为教科书通式，未在本文核对。**UNVERIFIED**
