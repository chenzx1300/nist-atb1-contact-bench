# C 族：颗粒与多物理（MPM / DEM / μ(I) / 黏聚 / 形状 / 工业粉体标定）

调研日：2026-12-12。预算执行：`web_search` 4/6、`web_extract` 2/4（共 3 个 URL）；代码仓元数据用 GitHub REST API 直查（不占检索预算，末次查询触发 rate limit，SudoDEM 的精确 push 日期据此标 UNVERIFIED）。
范围：CMAME / IJNME / CompMech / JCP 2022–2026 为主，经典方法回溯原始文献；无码最多 1 条。
Star / license / 最后 push 为 API 实测值或仓库页面原文，逐条注明来源。

**先说结论（缺口映射）**：本族能直接补 Newton 的是 **#2（MPM 无黏聚/含水率/颗粒形状，粉体标定难）**，共 4 条有码方法；**#1/#4 的接触**由 C5（无码，CMAME 2023）与 C6（有码，Chrono）补，二者都是**罚函数 / 段-段**，不是 mortar 弱形式——真正的 mortar-MPM 见 `A_contact.md` A2（Liang CMAME 2024，NO CODE），本文不重复。
**最有价值的一条事实**：Newton 的 `yield_pressure / tensile_yield_ratio / yield_stress` 三元组恰好是 Drucker–Prager 的 $(\mu,\,q_c)$ 参数化；Matter 的临界状态 $\mu(I)$ 模型里"拉压强度比 $\beta$"与 Newton 的 `tensile_yield_ratio` **语义相同**，因此 C1 是**参数级兼容的增量改造**，不是重写求解器。

---

### C1. Matter：黏聚 Drucker–Prager + $\mu(I)$ / critical-state $\mu(I)$（Blatny & Gaume, GMD 2025）

- **论文**：L. Blatny, J. Gaume, *Matter (v1): an open-source MPM solver for granular matter*, **Geosci. Model Dev. 18, 9149–9166 (2025)**, https://doi.org/10.5194/gmd-18-9149-2025（CC-BY 4.0，正文含全部本构方程）。
  本构出处：L. Blatny, J. M. N. T. Gray, J. Gaume, *A critical state μ(I)-rheology model for cohesive granular flows*, **J. Fluid Mech. 997, A67 (2024)**, https://doi.org/10.1017/jfm.2024.643。
  **期刊口径说明**：GMD 不在 BRIEF 清单内（清单外的"代码+模型描述"刊），但它是该本构**唯一公开实现**；公式本身发在 JFM（经典力学刊）。若严格要求清单内刊，本条应降级为"参考实现"，公式仍可照搬。
- **代码**：https://github.com/larsblatny/matter —— **GPL-3.0**（GitHub API 实测），95★，最后 push **2026-11-18**，C++17 + OpenMP，无重依赖；归档副本 DOI https://doi.org/10.5281/zenodo.15052337。README 实测可通过 `PlasticModel::DPMui` / `MCCMui` 直接选模型。
- **模块拆解**
  - 输入：粒子云（8 particles/cell 体积比）+ 解析"plate"边界或 `.vdb` 地形 SDF；材料参数表（$\mu_1,\mu_2,I_0,q_c,d_g,\rho_g,E,\nu$）。
  - 离散：显式 USL MPM；粒子-网格传输可选 PIC / FLIP / APIC / AFLIP（论文 Fig.5 显示 PIC 过耗散、AFLIP 对 $10\times$ 更小 $\Delta t$ 不敏感 → **传输格式对颗粒问题比格式精度更关键**）。
  - 本构：有限应变乘法分解 $\mathbf F=\mathbf F^E\mathbf F^P$，非关联流动（von Mises 塑性势 $g=q$）+ 锥顶投影消除 DP 奇异 + Pradhana 体积修正抑制剪胀。
  - 边界：**MIBF**（Material-Induced Boundary Friction）——把材料内部 $\mu$ 插值到网格作为**时空可变**的基底摩擦，省掉一个手调参数。
  - 并行：OpenMP 共享内存；1.6M 粒子三维黏聚坍塌，8×Xeon 6136 每 0.1 s 物理时间约 1 h 10 min（论文 Fig.10 caption 实测）。
- **解决什么**：一句话——在 DP 屈服面上同时挂"黏聚"和"率相关摩擦"，覆盖干砂→湿粉→雪崩的连续谱。关键公式（GMD Eq.11/12/19/21）：
  - 黏聚 DP：$q_y=\mu p+q_c$，$q=\sqrt{\tfrac12 \mathbf s:\mathbf s}$，$p=-\tfrac13\mathrm{tr}\,\boldsymbol\sigma$
  - 软化：$q_c=q_c^0\,e^{-\xi\varepsilon^{PS}}$（$\xi\to\infty$ 退化为脆性）——**这是"含水率"的可实现代理**：含水率↑ → $q_c$↑、$\xi$↓
  - $\mu(I)$：$\mu(I)=\mu_1+\dfrac{\mu_2-\mu_1}{I_0/I+1}$，$I=\dfrac{\omega\,\dot\gamma^{S}}{\sqrt{\bar p}}$，$\omega=\dfrac{I_0}{d_g\sqrt{\rho_g}}$
  - 黏聚下的正则化压力（避免 $p<0$ 时 $I$ 无定义，Berger 2015 / Vo 2020）：$\bar p=p+q_c/\mu_1$
  - MCC 黏聚（critical state）：$q=\mu\,(p+\beta p_c)$，$-\beta p_c$ 即各向同性拉伸强度，$\beta\equiv$ **拉压强度比** ⟵ 与 Newton `tensile_yield_ratio` 同义
- **Newton 缺口对应**：#2（无黏聚、无率相关摩擦、无颗粒尺度 $d_g$ 参数）。
- **集成设想**：接在 **Model / 本构层**，即隐式 MPM 的应力返回映射核（Warp kernel 内 per-particle 局部迭代），**不改** SolverBase 与 CollisionPipeline。
  - 新增 5 个标量：`q_cohesion`、`mu_1`、`mu_2`、`I0_over_dg_sqrt_rhog`（即 $\omega$）、`dg`；`tensile_yield_ratio` 复用为 $\beta$。
  - 应力更新内：先算 $p,q$ → 组装 $\bar p$ → 用上一步 $\dot\gamma^S$ 算 $I$ → $\mu(I)$ 替换 DP 的常数 $\mu$ → 屈服判据 $q\le \mu(I)p+q_c$。因 $\mu$ 依赖 $\dot\gamma^S$，**隐式一致性需要 1–3 次局部 Newton 迭代**（标量方程，Warp 里可用 `for` 循环 + 固定迭代次数，无 warp divergence 问题）。
  - 工作量：显式版 3 人日；隐式一致性（含 $I$ 的 $p\to0$ 正则化、锥顶投影）4 人日；应变软化 1 人日；与 Matter 对标验证（料仓卸料 + 坍塌）3 人日 → **约 11 人日 ≈ 2.2 人周**。再加 critical-state $\mu(I)$（引入 $p_c$ 硬化）**+5 人日 ≈ 1 人周**，累计 **3.2 人周**。
- **风险**：① **GPL-3.0**——若 Newton 为 Apache-2.0/BSD，只能"照公式重写"，不能链接其源码；② $\mu(I)$ 在 $\dot\gamma\to0$、$p\to0$ 双重奇异，必须用 Barker & Gray (JFM 2017) 部分正则化或 $\bar p$ 平移，否则隐式迭代发散；③ 率相关屈服使 return mapping 不再有闭式解，隐式 MPM 的切线刚度需数值近似（可能拖慢收敛）；④ $d_g$ 引入真实尺度，网格分辨率需 $d_g/\Delta x$ 有下界，粗网格上 $\mu(I)$ 退化为常数 $\mu$（尺度不变性丢失）。
- **证据等级**：**A**（GMD 正文 2.5/2.6/2.8/2.9 节公式、Fig.5/10/11 caption、Algorithm 1 与 Code-availability 段逐条读取；README 与 license 实测）

---

### C2. HydraxMPM：可微分 MPM + 单点（SIP）标定环境（Lubbe & Cheng, IACMAG 2026）

- **论文**：R. Lubbe, H. Cheng, *HydraxMPM: A JAX-Based, High-Performance Simulation Environment for Granular Flow Simulations*, **Proc. 17th IACMAG (Springer, 2026)**, https://doi.org/10.1007/978-981-95-5969-5_80；软件版本 DOI https://doi.org/10.5281/zenodo.15207774。
- **代码**：https://github.com/GrainLearning/HydraxMPM —— **BSD-3-Clause**（API 实测），13★，最后 push **2026-12-07**，纯 Python/JAX（`uv sync --extra gpu`），贡献者 2 人（Twente, Soil Micro Mechanics；EU TUSAIL 项目）。
- **模块拆解**
  - 离散：显式 USL MPM；PIC/FLIP/APIC/AFLIP 传输；1/2/3 阶 B-spline 基函数；level-set 边界 + 罚函数刚体接触 + slip/no-slip。
  - 本构：Drucker–Prager、Modified Cam-Clay、Newtonian fluid、**incompressible $\mu(I)$**（与 C1 的"弹塑性 $\mu(I)$"不同，这是把 $\mu(I)$ 当不可压黏塑性流体，需压力泊松求解）。
  - **SIP（Single Integration Point）**：同一套本构代码可脱离网格跑单点应力路径——三轴（排水/不排水）、等压/等体积剪切、等向压缩。
  - 求解器特性：JAX JIT + 自动微分 → **可微**；CFL 自适应步长。
- **解决什么**：把"粉体参数标定"变成**可微反问题**，且保证标定与仿真**用的是同一份本构**（消除"单元试验拟合一套、MPM 又实现一套"的经典不一致）：
  $\min_{\boldsymbol\theta}\ \sum_k\big\|\,\mathbf y_k^{\text{sim}}(\boldsymbol\theta)-\mathbf y_k^{\exp}\big\|^2,\qquad \nabla_{\boldsymbol\theta}=\text{AD}\big(\text{SIP/MPM}\big)$
- **Newton 缺口对应**：#2 的"工业粉体标定难"半边（不是本构半边）。
- **集成设想**：**离线层，不进运行时**。两条路：
  (a) 便宜路：Newton MPM 用固定参数跑"数值三轴"（单胞、周期边界），导出 $(p,q,\dot\gamma,e)$ 曲线，与实验对比，用 `scipy`/`optax` 拟合 → 本质是把 Newton 当 SIP 用；
  (b) 完整路：在 Hydrax 的 SIP 里用 AD 拟合 $\boldsymbol\theta$，再回灌 Newton 参数。
  工作量：(a) 3 人日 + 拟合脚本 2 人日；(b) 额外把 Hydrax 装起来并对齐本构假设 3 人日 → **合计 8–10 人日 ≈ 1.5–2 人周**。
- **风险**：JAX 与 Warp **双栈**，无代码复用，只有"参数与流程"可复用；仓库仅 13★、2 人维护，API 变动风险；不可压 $\mu(I)$ 需全局压力泊松求解，**不能**直接塞进 Newton 的显式/局部隐式 MPM（要搬只能搬"参数标定流程"）。
- **证据等级**：**B**（README 全文实读：features / 模型清单 / 依赖；论文仅读摘要级元数据，SIP 数学细节未核）

---

### C3. SudoDEM：非球形颗粒 DEM（形状 + 滚动阻力 + 黏聚）（Zhao & Zhao, CPC 2021）

- **论文**：S. Zhao, J. Zhao, *SudoDEM: Unleashing the predictive power of the discrete element method on simulation for non-spherical granular particles*, **Comput. Phys. Commun. 259 (2021) 107670**, https://doi.org/10.1016/j.cpc.2020.107670（PDF: https://sudodem.github.io/docs/pdfs/ZhaoandZhao2021.pdf）。
- **代码**：https://github.com/SudoDEM/SudoDEM —— **GPL-3.0**，97★，**已 ARCHIVED**（最后一版 v1.3.8，11 月发布，精确日期 UNVERIFIED——GitHub API 触发 rate limit）；后继 https://github.com/SudoDEM/SudoDEM-Phoenix —— **GPL-3.0**，17★，创建 2026-03-24。文档 https://sudodem.github.io/features.html。
- **模块拆解**
  - 框架：Yade 内核（C++ + Python 3 + OpenMP），继承 Yade 的 `CohFrictMat`（黏聚-摩擦）与 `RolFrictMat`（滚动阻力）材料族。
  - 形状库：superellipsoid / poly-superellipsoid / cylinder / cone / polyhedron（3D）、superellipse / disk（2D）；凹形用 clump 组合。
  - 接触检测（**占非球形仿真 97% 运行时间**）：AABB 粗筛 + 窄相三选一：**PCN**（parametric common normal，超椭球/超椭球柱）、**GJK**（多面体/柱/锥）、**hybrid PCN–GJK**。
  - 接触律：Hertz–Mindlin（仅超椭球）+ 线性弹簧；Coulomb 切向 $\|\mathbf F_t\|=\min(\|\mathbf F_t\|,\mu\|\mathbf F_n\|)$；**弹塑性滚动阻力**（论文 Eq.5）与扭转阻力。
- **解决什么**：把"颗粒形状效应"从**现象学滚动阻力**变成**可标定的几何参数**。核心两条（Eq.5，可直接搬进 Warp 接触核）：
  - 滚动：$\Delta M_r=\tfrac14\beta^2 k_n r_1 r_2\,\Delta\theta_r$，钳位 $|M_r|\le\tfrac14\xi\beta f_n r$
  - 扭转：$\Delta M_t=\tfrac12\beta^2 k_t r_1 r_2\,\Delta\theta_t$，钳位 $|M_t|\le 0.65\,\beta\mu f_n r$
  其中 $\beta$ = 接触半径相关的**形状参数**，$\xi$ = 局部微凸体压溃上限（与硬度相关），$r=\min(r_1,r_2)$。
- **Newton 缺口对应**：#2（颗粒形状）+ 部分 #1（rolling friction，Newton 目前无滚动阻力，粉体堆积角会系统性偏低）。
- **集成设想**：
  - **接触层（CollisionPipeline）**：Newton 已有 rasterized SDF 接触点，加"接触点力矩 + 塑性钳位"即可，与形状解耦——**3 人日**（含 per-contact 状态在 Warp 里的存储/重建）。
  - **连续体映射**：跑 DEM 参数扫描（长宽比 1.0 / 1.5 / 2.0 → 反演 $\mu_1,\mu_2$），把形状效应折算成 C1 的 $\mu(I)$ 参数——**5 人日**（可与 C4 共用同一批 DEM 算例）。
  - 合计 **8 人日 ≈ 1.5 人周**。
- **风险**：① 主库已归档（维护停滞），新特性只在 Phoenix（更不成熟）；② GPL-3.0；③ 非球形窄相在 GPU 上分支极度发散，Warp 化了也未必加速（PCN/GJK 是 per-contact while 循环，SIMT 不友好）；④ 形状→$\mu_1/\mu_2$ 的映射**非唯一**（同一 $\mu(I)$ 可由多种形状组合得到），必须固定 $\xi,\beta$ 的标定协议。
- **证据等级**：**A-**（CPC 论文正文 Eq.3–5、接触检测三算法、PCN/GJK 适用形状逐条读取；仓库 license/星标/归档状态来自仓库页面原文，精确 push 日期 UNVERIFIED）

---

### C4. LAMMPS `pair_style granular`：黏聚接触模型族 + 工业料仓算例（GPL-2.0）

- **论文**：无单一方法论文，模型来源见文档引用：Silbert et al., *Phys. Rev. E* 64:051302 (2001)（Hertz 接触）、Thornton & Yin, *J. Phys. D* 24:1942 (1991)（含黏附滑动）、Marshall, *JCP* 228:1541 (2009)（黏聚气溶胶 DEM）、Vyas et al., *Comput. Phys. Commun.* (2025)（改进 Velocity-Verlet）。
  **与本域最相关的近期验证线**：Zunker, Dunatunga, Thakur, Tang, Kamrin, *Experimentally validated DEM for large deformation powder compaction*, **Powder Technol. (2025) 120972**（`mdr` 模型，压实工况实验验证——LAMMPS 文档引用，本文未读全文，**UNVERIFIED 到具体参数**）。
- **代码**：https://github.com/lammps/lammps —— **GPL-2.0**（API 实测），3164★，最后 push **2026-12-11**；文档 https://docs.lammps.org/pair_granular.html / `granular_normal_models.html`（两页全文已读）。
- **模块拆解**
  - 法向模型：`hooke` / `hertz` / `hertz/material` / **`dmt`** / **`jkr`** / `mdr` / `epa/linear` / `epa/nonlinear`。
  - 切向：`linear_history`（真历史） / `mindlin` / `mindlin_rescale`（大重叠修正）；滚动 `sds`；扭转 `marshall`；阻尼 `tsuji` / `coeff_restitution` / `viscoelastic`；可选接触导热。
  - 工业件：`fix pour`（料仓/漏斗卸料）、`fix wall/gran`、`fix rigid` + 球形 clump（形状代理）。
- **解决什么**：给出**黏聚接触的标准闭式**，可直接反推出连续体屈服面的 $q_c$（这是把 DEM 与 C1 接起来的关键一环）：
  - DMT：$F_n=\dfrac{4}{3}E_{\text{eff}}R_{\text{eff}}^{1/2}\delta^{3/2}-4\pi\gamma R_{\text{eff}}$
  - JKR：$F_n=\dfrac{4Ea^3}{3R}-2\pi a^2\sqrt{\dfrac{4\gamma E}{\pi a}}$，$\delta=\dfrac{a^2}{R}-2\sqrt{\dfrac{\pi\gamma a}{E}}$，**拉脱力上限 $3\pi\gamma R_{\text{eff}}$**（$\delta<0$ 仍有吸引，且带滞回：未接触过的粒子对不吸引 → 这是"湿粉结拱"的物理来源）
  - 换算到连续体：$q_c \approx Z\,\dfrac{F_{\text{pull-off}}}{d_g^2}=\dfrac{3\pi\gamma R\,Z}{d_g^2}$，$Z$ = 平均配位数（压实/卸料时 4–6）
- **Newton 缺口对应**：#2（黏聚 + 含水率代理变量 $\gamma$）。
- **集成设想**：**不进求解器，作为标定与参照工具**。流程：小规模 DEM（直剪/坍塌/料仓 pour）→ 拟合 $(\mu_1,\mu_2,I_0,q_c)$ → 写入 C1 的 Newton 参数 → Newton 跑工业尺度 → 对比卸料流量/堆积角。
  工作量：脚本化三个参照算例 4 人日 + 反演 $q_c$ 的拟合 2 人日 + 验证报告 2 人日 → **8 人日 ≈ 1.5 人周**。
- **风险**：① 表面能 $\gamma$ **不可直接测量**（需用拉脱力实验或 AFM 反演），这是产业链上最常见的标定断点；② DEM→连续体映射**非唯一**（$\mu_1,\mu_2,I_0,q_c$ 四参数对一条宏观曲线欠定，至少要 2 个独立实验：堆积角 + 卸料流量）；③ GPL-2.0 不影响（只用它算数据）。
- **证据等级**：**A**（两页官方文档全文：法向/切向/滚动/扭转模型清单与 JKR-DMT 公式、拉脱力上限、`fix pour` 存在性）

---

### C5. DEM-enriched contact for MPM（Chen, Zhao, Zhao, Zhou, CMAME 2023）— NO CODE

- **论文**：H. Chen, S. Zhao, J. Zhao, X. Zhou, *DEM-enriched contact approach for material point method*, **CMAME 404 (2023) 115814**, https://doi.org/10.1016/j.cma.2022.115814（PDF: http://jzhao.people.ust.hk/home/PDFs/2023-CMAME-Shiwei.pdf）。
- **代码**：**NO CODE**（作者组未公开该接触方案的实现；同组公开的只有 SudoDEM，见 C3，接触律同源）。本条是本族唯一无码条目。
- **模块拆解**
  - 两类新接触：**particle–particle**（MPM 材料点 ↔ MPM 材料点，跨材料界面）与 **particle–structure**（材料点 ↔ 刚体/结构），均由 DEM 接触模型驱动。
  - 判据：以材料点本身为接触载体（每点带等效半径/法向），绕过 MPM 背景网格的单值速度场限制。
  - 接触律：罚函数法向 $f_n=k_n\delta_n+c_n\dot\delta_n$ + Coulomb 切向 $\|\mathbf f_t\|\le\mu f_n$。
  - 目标问题：多材料/多体共存时"多个材料边界条件同时施加"导致的数值不稳定（经典 MPM 接触方案的已知弱点）。
- **解决什么**：把 MPM 的接触从"网格/SDF 层面"下移到"材料点层面"，用 DEM 罚函数统一处理边界-粒子与粒子-粒子两类交互。验证算例：界面旋转与滑移、侵彻、颗粒冲击。
- **Newton 缺口对应**：#1（接触）＋ 隐式 MPM 的"rasterized SDF 碰撞"（把碰撞判定从 SDF 光栅化搬到点对/点-面）。
- **集成设想**：**CollisionPipeline + MPM 边界层**。需要：(a) 从粒子域抽取边界点并携带近似法向与等效半径（2 人日）；(b) 广相（体素哈希，复用现有 SDF 网格做 broadphase）（2 人日）；(c) 罚函数 + 切向历史 + 多材料一致性（3 人日）；(d) 罚刚度与 $\Delta t$ 的稳定性耦合——注意这与 Newton 现有 `K_eff` 饱和问题是**同一个病根**，需一并处理（3 人日）。合计 **10 人日 ≈ 2 人周**（无码重实现，无参照实现可对拍，风险溢价另计）。
- **风险**：① 无码，只能按论文重写，且论文未给全套参数；② 罚刚度选择与 dt 稳定性耦合，工业大 dt 下会退化（与 #4 同源）；③ 与 C1 的隐式 MPM 集成时，接触罚力进入残差需保证正定性；④ 多材料界面在 GPU 上要处理点-点、点-面混合拓扑，Warp 里需谨慎设计 `for` 循环边界。
- **证据等级**：**B**（摘要全文 + 作者页 PDF 链接 + 关键词/方法段；正文公式未逐条核）

---

### C6. Project Chrono SMC：罚函数接触 + 切向位移历史 + 网格面接触（BSD-3）

- **论文/文档**：接触体系 https://api.projectchrono.org/development/collisions.html ；切向位移历史对直剪结果的决定性作用见 A. Tasora 等，*On the Importance of Displacement History in Soft-Body Contact Models*, **J. Comput. Nonlinear Dyn. (2016)**, https://doi.org/10.1115/1.4031197 ；SMC/NSC 双体系与 SPH 耦合的工程验证见 *Coupling of an SPH-based solver with a multiphysics library*, **Comput. Phys. Commun. (2022)**, https://doi.org/10.1016/j.cpc.2022.108581 。
  **期刊口径说明**：Chrono 是"框架 + 文档"型来源，不是 2022–2026 顶刊新方法；收录理由是本族中唯一**有码的段-段接触实现**，且直接对应 Newton #4。
- **代码**：https://github.com/projectchrono/chrono —— **BSD-3-Clause**（API 实测），3208★，最后 push **2026-12-11**，C++。
- **模块拆解**
  - 两套接触体系：`ChSystemSMC`（**罚函数**，允许穿透，由 $E,\nu,e$ 反推 $k_n,k_t,c_n,c_t$，dt 需小）vs `ChSystemNSC`（**DVI 互补**，硬约束，需 VI 求解器，dt 可大 2–3 个量级）。
  - 法向：Hertz 型 $\mathbf F_n=\sqrt{\delta R_{\text{eff}}}\,(k_n\mathbf u_n-c_n m\mathbf v_n)$；切向：**真历史** $\mathbf u_t^{i}=\mathbf u_t^{i-1}+\mathbf v_t\Delta t$ 再投影到接触面（单步伪历史无法支撑静摩擦）。
  - 几何：球/盒/凸包 + **FEM 网格面接触**（三角面片做段-段，`ChContactSurfaceMesh`），颗粒 ↔ 变形体统一在同一 `ChSystem`。
  - 求解器：`ChSolverADMM` 可同时处理非光滑接触与有限元（唯一支持 NSC+FEM 的求解器）。
- **解决什么**：把接触刚度从"经验 `solref`"换成**由 $E,\nu,e$ 导出的物理量**，并用切向历史支撑静摩擦。这正是 Newton **#4**（实测 $K_\text{eff}$ 与 `solref` 非线性且在 dt=1 ms 约 26 kN/m 处饱和）的直接解法：$k_n\propto E^*\sqrt{R\delta}$，饱和来自"dt 稳定性上限"而非本构。
- **Newton 缺口对应**：#4（接触刚度非物理）+ #1（三角面段-段接触斑）。
- **集成设想**：**CollisionPipeline 层**替换 `solref/solimp` 的推导：由 `shape_material_ke/kd` 已有材料参数反算 Hertz 刚度，并对**每接触点保留切向位移历史**（需在 Warp 中分配 per-contact state buffer 并在 broadphase 复用 key）。工作量：刚度反演 3 人日 + 切向历史 4 人日 + 网格面段-段 4 人日 → **11 人日 ≈ 2 人周**。
- **风险**：① SMC 仍是**罚函数**，不是 mortar 弱形式（严格的 mortar-MPM 见 `A_contact.md` A2，无码）——不可能靠它消掉"接触斑 mesh dependency"；② 罚函数必须小 dt，工业大 dt 场景会退回到 #4 的老问题；③ BSD-3 兼容，但 C++ 类层次无法直搬，只能取公式；④ 切向历史需要稳定 contact key（rasterized SDF 的接触点每步重建，key 不稳定 → 这是真正的工程难点）。
- **证据等级**：**B**（文档页 + 两篇论文摘要；`ChContactSurfaceMesh` 的三角面段-段细节未读源码）

---

## 未覆盖 / 不采纳（诚实记录）

- **经典 $\mu(I)$ 原始文献**（GDR MiDi 2004；Jop, Forterre, Pouliquen, *JFM* 2006；da Cruz et al. 2005）——公式来源，无代码，已通过 C1 间接覆盖。
- **Dunatunga & Kamrin, *JFM* 2015（$\mu(I)$ 弹塑性 MPM 原始框架）**——arxiv.org/pdf/1411.5447 有全文，但**无公开仓库**，且其实现已被 C1 超越（C1 有黏聚与软化）。UNVERIFIED：未核实是否有第三方复现。
- **Liang et al., CMAME 431 (2024) 117294（MPM mortar STS）**——已知线索，仓库仅动画无源码，**已在 `A_contact.md` A2 详细记账，此处不重复**。
- **MPMxDEM / FEMxDEM（Zhao 组耦合框架）**——CPC 论文仅"提到可耦合"，未见公开仓库；**UNVERIFIED，不列入**。
- **Anura3D（MPM，免费但非开源）/ Karamelo（MATLAB MPM）/ Uintah（Apache-2.0，但 MPM 组件久未更新）**——均在 C1 论文的"已有开源 MPM"列表中出现，**本轮预算内未逐一核实其 license 与活跃度，UNVERIFIED**。
- **MFiX / MFiX-Exa（CFD-DEM）**——`api.github.com/repos/mfix/mfix` 返回空（仓库路径可能已变），**UNVERIFIED，不列入**。若需要气-固两相（气力输送、流化），下一轮单独调研。

## 工作量汇总

| 条目 | 内容 | 工作量 | 缺口 | 许可风险 |
|---|---|---|---|---|
| C1 | 黏聚 DP + $\mu(I)$（显式/隐式） | 11 人日（2.2 人周） | #2 | GPL-3.0（需重写） |
| C1+ | critical-state $\mu(I)$（$p_c$ 硬化） | +5 人日（+1 人周） | #2 | 同上 |
| C2 | SIP/可微分标定流程 | 8–10 人日（1.5–2 人周） | #2（标定） | BSD-3（干净） |
| C3 | 滚动阻力 + 形状→$\mu_1/\mu_2$ 映射 | 8 人日（1.5 人周） | #2 / #1 | GPL-3.0（需重写） |
| C4 | LAMMPS JKR/DMT 标定 → $q_c$ | 8 人日（1.5 人周） | #2 | 工具用途，无污染 |
| C5 | DEM-enriched MPM 接触 | 10 人日（2 人周） | #1 / #4 | 无码，重实现 |
| C6 | SMC 刚度反演 + 切向历史 | 11 人日（2 人周） | #4 / #1 | BSD-3（干净） |

全部做完约 **10–11 人周**；只做 Top-3 约 **5 人周**。

## Top-3（按 工业收益 / 工作量 排序）

1. **C1（Matter 的黏聚 DP + $\mu(I)$，2.2 人周）**——唯一一条**直接补 #2 主缺口且参数级兼容**的方案：Newton 现有 `yield_pressure/tensile_yield_ratio/yield_stress` 只差 `q_c`、$\mu_1/\mu_2$、$\omega$ 三个标量就能变成工业粉体本构。料仓卸料（Matter 自带 silo 算例图 11）、输送（率相关摩擦）、压实（软化 $q_c$）三个场景全覆盖。先做显式版（3 人日）即可拿到可对比的结果，隐式一致性后补。
2. **C3（SudoDEM 滚动阻力 + 形状映射，1.5 人周）**——最便宜的"形状效应"落地：滚动阻力只是接触点力矩 + 塑性钳位（公式 Eq.5，两行），却能把堆积角从系统性偏低修到物理区间；形状→$\mu_1/\mu_2$ 的映射可与 C4 共用 DEM 算例，边际成本低。
3. **C4（LAMMPS JKR/DMT → $q_c$ 标定，1.5 人周）**——**它是 C1 的参数来源**，单独看只是"算了几个 DEM 算例"，但把 C1 从"能跑"变成"标定过"。JKR 拉脱力 $3\pi\gamma R$ 给出 $\gamma\to q_c$ 的解析桥（$q_c\approx 3\pi\gamma R Z/d_g^2$），是文档里最容易被忽略、工业上最卡脖子的一环。

**次选 / 视需求上**：C6（2 人周）——若工业场景以大 dt + 金属工具接触为主（挖掘、压实），#4 的接触刚度饱和比本构更痛，此时 C6 提到第 2 位。C5 虽然有码缺口但**无参照实现可对拍**，建议放到 C1/C6 之后再说。C2 仅在需要"自动化参数反演"时才值得付 JAX 双栈的代价。
