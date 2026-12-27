# 调研 Brief：计算力学顶刊方法 → Newton 工业适配

## 目标

在计算力学顶级期刊中，找出**有开源代码**、且能弥补 Newton 工业 sim2real 缺口的方法，
最终形成一份“方法族 → 论文 → 代码 → Newton 集成点 → 工作量/收益”的决策文档。

## 期刊范围（优先级从高到低）

1. Computer Methods in Applied Mechanics and Engineering (CMAME)
2. International Journal for Numerical Methods in Engineering (IJNME)
3. Computational Mechanics (Springer)
4. Archives of Computational Methods in Engineering (ACME，综述优先)
5. Journal of Computational Physics (JCP，颗粒/MPM/SPH)
6. Computers & Structures / Finite Elements in Analysis and Design
7. International Journal for Numerical and Analytical Methods in Geomechanics

## 时间范围

2022–2026 为主；经典方法（mortar、Craig-Bampton、POD-DEIM、μ(I)）可以引用原始文献。

## 关注的方法族（每族一个文件）

- A 接触与摩擦：mortar / segment-to-segment、barrier、NCP、IGA contact、partial slip、rolling friction
- B 降阶与超降阶：POD/DEIM/ECM/ECSW、Hybrid Hyper-Reduction (HHR)、parametric ROM、digital twin
- C 颗粒与多物理：MPM、DEM、SPH、FEM-DEM/MPM 耦合、μ(I) 流变、黏聚颗粒
- D 材料本构：J2 塑性、损伤/相场断裂、近场动力学、晶体塑性、粘弹/各向异性
- E 几何与多尺度：IGA/trimmed NURBS、VEM、FE²/均质化、CAD 保真
- F 开源框架与耦合：preCICE、deal.II、FEniCSx、MFEM、Yade、Project Chrono、SOFA

## Newton 现状（用于判断“缺口”，不要重复已有能力）

- 9 个求解器：MuJoCo（广义坐标+软约束 CG/Newton）、XPBD、VBD、Featherstone、SemiImplicit、
  Kamino（PADMM/SCC/LOX）、Steel、Implicit MPM（Drucker-Prager 类屈服，无黏聚）、Style3D。
- 已有：hydroelastic 压力场接触（实验性，SDF、三角面片→接触点、支持摩擦）、
  shape_material_ke/kd 力空间刚度、rod（E/ν）、XPBD tet 的 Lamé→柔度转换、coupled ADMM。
- 缺口（重点）：
  1. 无 ROM/降阶后端；接触斑与部分滑移（pre-sliding）缺失；
  2. MPM 无黏聚/含水率/颗粒形状，工业粉体标定难；
  3. 无金属塑性/损伤/相场；无 IGA/CAD 保真接触；
  4. 接触刚度参数非物理：实测 K_eff 与 solref 非线性、且饱和（dt=1ms 约 26 kN/m 上限）；
  5. 多物理耦合（ADMM）实验性，缺工业级界面一致性保证。

## 每个方法的输出格式（Markdown，一个方法一节）

```
### <方法名>（<第一作者> et al., <期刊> <年>）
- 论文：标题 + DOI/链接
- 代码：仓库 URL + license + stars（没有就写 NO CODE）
- 模块拆解：输入/离散/求解器/接触或本构/并行策略
- 解决什么：一句话 + 关键公式（KaTeX 行内）
- Newton 缺口对应：映射到上面 1-5 哪一条
- 集成设想：接到 SolverBase / CollisionPipeline / Model / coupled ADMM 的哪一层，估计工作量（人日/人周）
- 风险：数值稳定性、许可、GPU 可移植性、数据需求
- 证据等级：A=读过论文+代码；B=读过摘要+README；C=仅搜索片段（标注 UNVERIFIED）
```

## 质量要求

- 每条事实带 URL；没核实的标 UNVERIFIED，不要猜。
- 代码仓必须给 license 和最近更新时间（GitHub API 或页面）。
- 不要罗列“某某综述”，要给可实现的模块。
- 每个文件最后给一个 Top-3 推荐（按 工业收益/工作量 比排序）。

## 预算

每个 agent：最多 6 次 web_search、4 次 web_extract；写一个文件；返回 <200 字摘要。
