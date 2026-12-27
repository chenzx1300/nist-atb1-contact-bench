# 柔性体装配评测集 / 任务包扫描（SOFT_BENCH_SWEEP）

- 执行日期：2026-12-26（UTC）
- 任务：为「车门密封胶条（weatherstrip / door seal / EPDM）、线束/DLO 插接、护套/grommet 压装」找开源评测集 / 任务包，
  判断能否用来验证 **硬接触 barrier** 与 **Newton（VBD/XPBD/粒子 barrier）** 的柔性体装配能力。
- 纪律：查不到写 **UNVERIFIED**，不推测、不补全；每条事实带 URL。
- 预算使用：`web_search` 15 次 + `web_extract` 3 次（共 **18/20**）；GitHub REST **1/12**（`api.github.com/.../mujoco/git/trees` 一次，用于枚举 `model/flex/`）；
  其余元数据走 `shields.io` JSON 与 `raw.githubusercontent.com`（不占配额）。原始快照在 `raw/`：
  `search_{softgym,daxbench,garmentlab,dlo,grommet,sapien,isaacdef,mjcflex,wirecraft,sapienfem,sealins,grommetins,connectorins,aic,softgymgpu}.json`、
  `*_README.md`（softgym 除外，见下）、`extract_gasket.json`、`arxiv_2107_05695.json`、`gh_mujoco_tree.json`。
- **对 "ccl" 的理解**：仓库内（本工作区 + `research/` + `docs/` + `experiments/`）**没有任何名为 `ccl` 的模块/文档**（grep 无命中）。
  本文把「用 ccl 能否验 barrier/Newton」统一读作：**本机自有接触/barrier 原型（即 v1 里的 V3 R3 显式 barrier + MuJoCo CPU 管线）
  能否在该候选上跑出「barrier vs 软接触 / Newton」的可比对照**，判定标准 = ①CPU 可跑 ②能注入/替换接触律 ③能读出接触力或穿透 ④几何/间隙可控到 mm–0.1 mm。
  该读法为 **UNVERIFIED**（若 ccl 指具体某个库，请补充路径，我按 ①②③④ 重判）。

---

## 0. 结论（先给答案）

1. **「weatherstrip / EPDM 密封条压装」「grommet / 护套压装」的开源评测集或任务包：0 个。** 检索只命中工业论文（MDPI 垫圈材料、SAE 密封条仿真、
   ASME EPDM 粘弹表征、TU/e 硕士论文《Robotic Assembly of Weatherstrips》）与 Hugging Face 上个别名字带 door/closure 的无关数据集。
   汽车行业开源任务包 **UNVERIFIED（未找到任何一家 OEM / 材料厂发的 sealed-strip 装配包）**。
2. **最贴题的 DLO 插接基准是 WireCraft（CoRL 2026 Spotlight，Isaac Lab + PhysX FEM 线缆，96 环境，连接器插入 / 卡扣走线 / 槽内就位）**，
   主题与工业线束几乎逐字对应，有腕部 F/T 传感器 demo 与真机 UR5 轨迹，但**必须 Isaac Sim + RTX GPU，CPU-only 本机跑不了**。
3. **唯一与「垫圈压入槽」同构的真实任务**：BerkeleyAutomation 的 **Automating Deformable Gasket Assembly（CASE 2024）**，真机 UR5 + 顶置相机，
   有 4 档插入率/对齐率评分与真机数据、CAD，但**没有仿真**，也**未见力/柔顺控制**（页面与 README 均无 force/impedance 字样）。
4. **本机能落地的只有 MuJoCo 与 Newton 自带的连接器模型**：
   - MuJoCo 仓 `model/flex/` 自带 **`rj45.xml`、`usbc.xml`、`osfp.xml`**（还有 `cable.xml`、`coil.xml`、`curved_rods.xml`、`belt.xml`、`press.xml`、`tape_peel.xml`），
     即「柔性卡扣插入硬壳」的原厂模型，**CPU + Apache-2.0**，可直接复制到 v1/sim 当对照场景；
   - Newton 仓 `examples/contacts/example_contacts_rj45_plug.py` 是同一拓扑的 VBD 版（Rod 线缆 + 可变形 latch + `SolverVBD`），
     而且我在源码里确认：**Newton 的 VBD 软体/粒子接触本来就是 log-barrier**（`particle_vbd_kernels.py:737-746`），但**刚-刚接触不是**（默认 `soft_contact_ke` + `rigid_soft_contact_use_log_barrier=False`）。
     这意味着：**Newton 可以在「柔性体」上扮演 barrier 方，但不能在「刚-刚」上扮演 barrier 方**——这点直接影响对照表怎么排。
5. **修正 brief 里的两个编号错误**：SoftGym = **arXiv 2011.07215**（CoRL 2020）；**arXiv 2107.05695 是超导论文**
   （"Collective excitations in two-band superconductors"，cond-mat.supr-con，已抓取确认）。DaXBench = **ICLR 2023 Oral**（arXiv 2210.13066），
   不是 NeurIPS 2022。

---

## 1. 候选总表

| 名字 | 链接 | 许可 | 后端 / 柔性体方法 | 任务 | 测力? | 真机? | 星 / 最近 push | CPU | 定位 |
|---|---|---|---|---|---|---|---|---|---|
| **WireCraft** (arXiv 2606.18097, CoRL 2026) | https://github.com/DORLR/WireCraft ；https://chongyuzhu.com/wirecraft | LICENSE 文件头为 Isaac Lab 版权行（BSD-3-Clause 系，shields 未识别 → **待人工确认**）；Isaac Sim/资产另有 NVIDIA 许可 | Isaac Lab 2.2.1 + Isaac Sim 4.5/5.1；**PhysX FEM 体积/线段线缆** + 铰接杆两种模型 | 96 环境 = 3 机器人（UR5/Franka/Trossen）× 2 线缆模型 × {**连接器插入**、卡扣走线、槽内就位} × 8 连接器 | **有**：`scripts/wirecraft/demo_ft_sensor.py`（腕部 F/T 传感器 demo）；主指标为成功率（RL/IL 基线） | **有**：轨迹来自仿真 + 真实 UR5；LeRobot v3 数据集流程 | 18 / 2026-12 | **否**（Isaac Sim 需 RTX） | 主题最贴近的 SOTA 基准；GPU-only |
| **DLO-Lab** (arXiv 2606.04206, ICML 2026) | https://github.com/UMass-Embodied-AGI/DLO-Lab | Apache-2.0 | **Genesis**；`ROD` 材质 + `Rod/ParameterizedRod`，可微；代码写 `gs.init(backend=gs.gpu)` | 8 任务：coiling / gathering / lifting / separation / slingshot / unknotting / wiring_post / wrapping | 否 | 否 | 35 / 2026-10 | 否（默认 GPU 后端） | DLO 可微基准；**无插接** |
| **SoftGym**（arXiv **2011.07215**, CoRL 2020） | https://github.com/Xingyu-Lin/softgym | BSD-3-Clause | **PyFlex / NVIDIA Flex**（粒子 PBD），GPU 专属 | 布料折叠/展平、绳索、倒水（任务清单细节 **UNVERIFIED**，README 抓取 404） | 否（无 F/T 接口） | 否 | 359 / 2022-01 | **否**（PyFlex 明确需 NVIDIA GPU，见 `search_softgymgpu.json`） | 历史基线，非装配 |
| **DaXBench**（arXiv 2210.13066, **ICLR 2023 Oral**） | https://github.com/AdaCompNUS/DaXBench | Apache-2.0 | 自研可微仿真（JAX，plasticine/MPM 类） | 倒液、擦绳、折衣、弹塑性雕塑 | 否 | 否 | 73 / 2023-11 | 理论可（JAX CPU）但设计为 GPU，**未实测** | DOM 可微基准，非装配 |
| **GarmentLab**（NeurIPS 2024） | https://github.com/GarmentLab/GarmentLab | **not specified**（shields 返回 "not specified"） | Isaac Sim 4.0.0 + PBD **与 FEM** | 20 任务 / 5 组，服装-服装、服装-人体；11 类衣物、9000+ 资产 | 否 | 有 real-world benchmark 页面（garmentlab.readthedocs.io/.../realworldbenchmark） | 193 / 2025-03 | 否 | 服装操作；**无装配/插入** |
| **gasket-assembly**（Automating Deformable Gasket Assembly, CASE 2024, arXiv 2408.12593） | https://github.com/BerkeleyAutomation/gasket-assembly ；https://berkeleyautomation.github.io/robot-gasket/ | Apache-2.0 | **无仿真**：真机 UR5 + 顶置相机（可选 ZED），分段 place+press 脚本/策略 | 柔性垫圈压入直线/梯形槽（端点/中点/半程点/四分位点分段，4 档插入率 + 4 档对齐率评分） | **否**（页面/README 无 force/impedance/tactile 字样；论文正文 **UNVERIFIED**） | **是**（真机数据 Google Drive + CAD） | 星数 **UNVERIFIED**（shields 空）/ 2024-08 | N/A（真机脚本） | 与 weatherstrip 同构的**真实任务 + 评分细则**，不是仿真基准 |
| **Newton rj45 例**（仓内，26f4fbc，2026-12-11） | https://github.com/newton-physics/newton/blob/main/newton/examples/contacts/example_contacts_rj45_plug.py | Apache-2.0（仓） | Newton **VBD**（`SolverVBD`, iterations=12, rigid_gap=5 mm）+ `newton.Rod` 线缆（bend_stiffness 10, damping 1） | RJ45 插头-插座插入：卡扣偏转、锁定、拔出 | 可（接触力 `CONTACT_KE=1e5`、`contact_ke/kd`；无 F/T 传感器例） | 否 | 仓 stars/push **UNVERIFIED**（本轮未查） | **是**（Newton 装在本机；CPU 运行 **未实测**） | **本机可跑的 DLO+卡扣插入参考实现** |
| **MuJoCo flex 连接器模型** `model/flex/rj45.xml`、`usbc.xml`、`osfp.xml` | https://github.com/google-deepmind/mujoco/tree/main/model/flex | Apache-2.0 | MuJoCo 3.x `flex`/`flexcomp`（体/壳四面体-三角网格，自带接触力、约束力、被动力） | RJ45 / USB-C / OSFP 插头-插座（含 latch/clip/boot 分段），另有 `cable.xml`、`coil.xml`、`curved_rods.xml`、`press.xml`、`tape_peel.xml` | 可（`mj_contactForce` / `qfrc_constraint`） | 否（对应硬件规格公开） | N/A（属 MuJoCo 主仓） | **是** | **本机 barrier 对照的第一顺位场景** |
| **poisson-labs/cable-insertion** | https://github.com/poisson-labs/cable-insertion | MIT | **MuJoCo**：4 段铰接缆链（球铰 + 扭转阻尼）+ 圆柱端子，1 kHz 物理 / 10 Hz 控制 | 线缆端子插入（成功阈值 **2 cm**），PPO 基线 100% | 否（可自算 MuJoCo 接触力） | 否 | 0 / **UNVERIFIED** | **是** | 最小可跑 MuJoCo DLO 插入起点；玩具级（2 cm） |
| **AIC cable-insertion 数据**（Intrinsic AI for Industry Challenge） | https://www.intrinsic.ai/events/ai-for-industry-challenge ；HF 例：https://hf-mirror.com/datasets/yosubshin/aic-cable-insertion_sample | HF 样本标 `apache-2.0` | Gazebo 仿真 + 真实 workcell 遥操作（ROS 2 `.mcap`） | 线缆插接（连接器插入端口） | **UNVERIFIED**（mcap 是否含 F/T 未查） | **是**（真机工作单元） | HF 多份 1K–10K 规模样本；仓 stars N/A | N/A（数据）；Gazebo 需 GPU 渲染 | **真机锚点数据源**（与 gasket 真机数据互补） |
| SAPIEN 3 | https://github.com/haosulab/SAPIEN ；https://sapien-sim.github.io/docs/user_guide/advanced/physx.html | **UNVERIFIED**（shields 空） | PhysX 刚体/关节；**PhysX 文档页 0 次出现 "deformable"**；issue #181 用户请求软体支持 | — | — | — | — | — | **排除**：无柔性体 |
| Isaac Lab Deformables（文档） | https://isaac-sim.github.io/IsaacLab/develop/source/concepts/deformables.html | 文档（Isaac Lab BSD-3 系） | 三类：Volume（TetMesh）/ Surface（Mesh）/ Cable（BasisCurves 胶囊段）；**Newton 后端亦支持，按 USD 拓扑判定** | 示例与任务见文档（软体、布、绳/软管/线束） | 有 Contact/IMU/Joint Wrench 传感器章节（力可读） | 否 | N/A | 否（Isaac Sim 需 GPU） | **Newton 柔性体的官方使用路径** |
| MuJoCo `flexcomp` | https://mujoco.readthedocs.io/en/stable/modeling.html#deformable-objects | Apache-2.0 | MuJoCo 3.0+ 的 `deformable` 组：`flex`（底层）+ `flexcomp`（建模层） | 见 `model/flex/` 51 个 XML（下文 5.1 列全） | 可 | 否 | N/A | **是** | 本机软接触/柔性对照基线 |
| Peg-in-Bench（arXiv 2609.00906） | https://arxiv.org/abs/2609.00906 | **UNVERIFIED** | 3D 打印模块化**刚体**销孔 | 高精度销孔泛化 | 否（摘要只谈对齐/公差） | 有实物件 | **UNVERIFIED** | — | 刚体邻域；**非柔性体**，不纳入本表主评 |
| REASSEMBLE（arXiv 2502.05086） | https://tuwien-asl.github.io/REASSEMBLE_page/ | 论文 CC-BY-4.0 | 真机多模态（NIST ATB1，17 物体，pick/insert/remove/place） | NIST 装配板 1（**刚体**） | 有多模态（含力？**UNVERIFIED**） | 是 | 仓内已有 `raw/reassemble_README.md` | N/A | 已有真机锚点；非柔性体 |

---

## 2. 逐候选：能否用本机 barrier 原型 / Newton 做验证

| 候选 | 一句话判断 |
|---|---|
| **MuJoCo `model/flex/rj45.xml` / `usbc.xml` / `osfp.xml`** | **能，且是第一顺位。** CPU、Apache-2.0、几何与卡扣拓扑现成；flex 接触走 MuJoCo 软约束（solref/solimp），正好是 v1 里 B0 的对手；把 V3 R3 barrier 力按现有 `sim/scene_panda_peg.xml` 方式注入即可得到「RJ45 卡扣插入：软接触 vs barrier」；`mj_contactForce` 直接出穿透/接触力。**唯一缺口**是间隙尺度（这些是消费级连接器，间隙 mm 级，不是 0.104 mm）——需要改几何或缩比。 |
| **Newton `contacts_rj45_plug`** | **能做 Newton 侧的同一场景对照。** 同一 RJ45 拓扑、VBD + Rod 线缆、`rigid_gap=5 mm`、`CONTACT_KE=1e5`；但**必须知道 Newton 的刚-刚接触是罚函数不是 barrier**（`solver_vbd.py:492` `rigid_soft_contact_use_log_barrier: bool = False`），所以它只能做「软接触/VBD 罚接触」这一列，不能当「barrier 参照」。真正 barrier 只在粒子/软体侧（`particle_vbd_kernels.py:737-746`，C2 log-barrier）。CPU 可跑 **未实测**（Warp 需 CPU device，本机 Warp 可用性待测）。 |
| WireCraft | **不能验（本机跑不了）。** 主题最贴（连接器插入 + 卡扣 + 走槽、FEM 线缆、8 种连接器、F/T demo、真机 UR5 轨迹），但 Isaac Sim 4.5/5.1 需 RTX GPU；CPU-only 无解。价值在**任务定义与评分口径可照抄**（连接器插入成功率、F/T 曲线、真实轨迹），以及论文/数据可作「工业界认可」的引用证据。 |
| DLO-Lab | **不能验插入**（任务里没有插接；Genesis 默认 GPU 后端；可微 rod 更适合做系统辨识而非 barrier 对照）。可作参考：wiring_post（绕柱）可作为「线缆-刚性体接触」旁证，但需改后端、成本高。 |
| SoftGym | **不能。** GPU-only（PyFlex 需 NVIDIA GPU），任务全是布料/绳索/流体，无装配、无力。**仅作引用**：说明「柔性体基准史 = 布料/流体，无装配」，反而是我们立题的空缺证据。 |
| DaXBench | **不能。** 可微 JAX，任务是倒液/擦绳/折衣/雕塑，无插接、无力；且 2023 后无更新。 |
| GarmentLab | **不能。** 服装 20 任务，无装配/插入；Isaac Sim 4.0 GPU；许可未声明（引用有风险）。 |
| gasket-assembly | **不能「验」，但能「定题」**：真机垫圈压入槽的真实数据 + 4 档成功率评分 + CAD，可直接借来定义我们自建 weatherstrip 任务的评分与几何；无仿真、无力信号，无法承载 barrier 对比。 |
| poisson-labs/cable-insertion | **勉强能跑，但不能当证据**：MuJoCo + CPU + MIT，可 10 分钟起一个「MuJoCo 铰接缆 + 插入」玩具场景；但 2 cm 成功阈值、0 星、无 benchmark 协议、无真机，只能当代码起点。 |
| AIC cable-insertion 数据 | **不能验（无仿真器接口）**，但可作**真机锚点**（真实工作单元的线缆插接演示，Apache-2.0 样本）；是否含 F/T **UNVERIFIED**。 |
| SAPIEN 3 / ManiSkill | **排除**：无 deformable（PhysX 文档 0 命中，issue #181 仍在请求）。 |
| MuJoCo flexcomp / Isaac Lab Deformables | **是工具不是基准**：前者是本机柔性体基线；后者给出 Newton 后端对 Volume/Surface/Cable 的官方支持路径（按 TetMesh/Mesh 拓扑判定），可用来证明「Newton 的柔性体路线被 NVIDIA/Isaac Lab 正式支持」。 |

---

## 3. Newton 仓自带相关例子（`~/sim2real/newton/newton/examples/`，commit 26f4fbc 2026-12-11，逐个一行）

### 3.1 `cable/`（线缆，均为 VBD/Rod）
- `cable/example_cable_bundle_hysteresis.py` — 线束弯曲迟滞（bundle hysteresis）
- `cable/example_cable_cross_slide_table.py` — 线缆在桌面上交叉滑动
- `cable/example_cable_initial_rest_pose.py` — 线缆初始静止位形
- `cable/example_cable_pile.py` — 线缆堆叠
- `cable/example_cable_plectoneme.py` — 线缆纽结（plectoneme）
- `cable/example_cable_twist.py` — 线缆扭转
- `cable/example_cable_y_junction.py` — Y 型分接线束

### 3.2 `cloth/`
- `cloth/example_cloth_bending.py`、`cloth/example_cloth_franka.py`、`cloth/example_cloth_h1.py`、`cloth/example_cloth_hanging.py`、`cloth/example_cloth_poker_cards.py`、`cloth/example_cloth_rollers.py`、`cloth/example_cloth_style3d.py`、`cloth/example_cloth_twist.py`

### 3.3 `softbody/`
- `softbody/example_softbody_franka.py` — 软体被抓取
- `softbody/example_softbody_hanging.py` — 软体悬挂

### 3.4 `contacts/`（与装配最相关的一组）
- `contacts/example_contacts_rj45_plug.py` — **RJ45 插头-插座插入，VBD + Rod 线缆，卡扣偏转/锁定/拔出（唯一现成「柔性卡扣插接」例）**
- `contacts/example_adaptive_collision.py` — 自适应碰撞
- `contacts/example_balance_bird.py` — 平衡鸟
- `contacts/example_brick_stacking.py` — 砖块堆叠
- `contacts/example_domino_spiral.py` — 多米诺螺旋
- `contacts/example_newton_cradle.py` — 牛顿摆
- `contacts/example_nut_bolt_hydro.py` — 螺母螺栓（水力/静压变体）
- `contacts/example_nut_bolt_sdf.py` — 螺母螺栓（SDF 碰撞）
- `contacts/example_pyramid.py` — 棱锥堆叠

### 3.5 `multiphysics/`（刚-柔耦合 / solver 耦合）
- `multiphysics/example_admm_contact_solver.py` — ADMM 接触求解器
- `multiphysics/example_balls_dropped_into_bag.py` — 球落入柔性袋（刚-软）
- `multiphysics/example_franka_cable_ik_pick_place.py` — Franka 线缆 IK 抓放
- `multiphysics/example_kamino_mujoco_admm_solver.py`
- `multiphysics/example_mujoco_franka_vbd_cable_admm_solver.py`
- `multiphysics/example_mujoco_mpm_coupled_solver.py`
- `multiphysics/example_mujoco_vbd_admm_solver.py`
- `multiphysics/example_mujoco_vbd_coupled_solver.py`
- `multiphysics/example_mujoco_xpbd_coupled_solver.py`
- `multiphysics/example_parcel_sorting_conveyor.py` — 包裹分拣输送带
- `multiphysics/example_proxy_joint_gripper.py`
- `multiphysics/example_rigid_soft_contact.py` — **刚-软接触（barrier/软接触对照的最小场景）**
- `multiphysics/example_softbody_dropping_to_cloth.py`
- `multiphysics/example_softbody_gift.py`
- `multiphysics/example_vbd_dat_rigid_soft.py`
- `multiphysics/example_vbd_mpm_coupled_solver.py`
- `multiphysics/example_xpbd_mpm_coupled_solver.py`
- `multiphysics/example_xpbd_vbd_coupled_solver.py`

### 3.6 `vbd/`（VBD 的线缆/布料/接触专题，最贴近我们的 solver 问题）
- `vbd/example_cable_bend_stiffness.py`、`vbd/example_cable_bend_twist_analytic.py`、`vbd/example_cable_dahl_hysteresis.py`（Dahl 迟滞=橡胶类材料滞回！）、`vbd/example_cable_michell_threshold.py`、`vbd/example_cable_torsion_material_mapping.py`、`vbd/example_cable_twist_buckling.py`、`vbd/example_cable_twist_transfer.py`
- `vbd/example_cloth_stiff_material_hanging.py`、`vbd/example_cloth_stiff_material_stretch.py`
- `vbd/example_rigid_contact_friction.py`、`vbd/example_vbd_rigid_rigid_contact.py`
- `vbd/example_vbd_gripper_soft_grid.py`、`vbd/example_vbd_gripper_soft_triangle.py`
- `vbd/example_vbd_soft_rigid_contact.py`、`vbd/example_vbd_soft_rigid_mix_contact.py`

### 3.7 其它相关目录（仅列存在的工具）
- `mpm/`（10 例：granular / multi_material / snow_ball / pinch_carry / viscous / water_dam_break …）— 体积可变形
- `kamino/`、`steel/`、`style3d`（`newton/_src/solvers/` 下另有 `implicit_mpm`、`style3d`、`mujoco`、`xpbd`、`vbd` 求解器）

**Newton 仓内是否有 weatherstrip / grommet / seal 例：没有（0 命中）。**

### 3.8 Newton 源码里关于 barrier 的硬事实（对判定极重要）
- `newton/_src/solvers/vbd/particle_vbd_kernels.py:737-746`：粒子/软体自接触与刚-粒子接触走 **C2 log-barrier**（注释 "Log-barrier region: E ∝ -ln(dis)"，`d_min` 以下二次延拓）。
- `newton/_src/solvers/vbd/solver_vbd.py:492, 636-637`：`rigid_soft_contact_use_log_barrier: bool = False` —— 刚-软法向接触**默认仍是二次罚**，需显式打开才用 log-barrier。
- `solver_vbd.py:1963-1965, 3826-3828`：刚-刚/软接触走 `soft_contact_ke / soft_contact_kd / soft_contact_mu`（罚函数）。
- ⇒ **结论**：Newton 可当「柔性体接触用 barrier」的一列（VBD log-barrier），**不能**当「刚-刚硬接触 barrier」的一列。我们的 V3 barrier 与之不可互换，对照表要分开陈述，否则会被评审抓「同词不同物」。
- **2026-12-26 补充（实测修正）**：该 log-barrier 只在穿透 > r/2 时才与二次罚分叉（`rigid_vbd_kernels.py:2102`，见 `research/FLEX_PROBE_NEWTON.md`）；默认 r=3 mm 时 1–1400 µm 穿透下两者逐位相同，VBD 软-刚例子 60 帧开/关该 flag 结果 16 位小数一致。要用它必须先把粒子半径压到 ≤2×目标穿透（0.1 mm 间隙 → r ≤ 0.2 mm）。

---

## 4. MuJoCo `model/flex/` 全清单（51 个 XML，`gh_mujoco_tree.json`）

与装配/接触直接相关：**`rj45.xml`、`usbc.xml`、`osfp.xml`**（连接器插接）；`cable.xml`、`coil.xml`、`curved_rods.xml`、`belt.xml`、`knot.xml`、`tape_lift.xml`、`tape_peel.xml`、`press.xml`（压装/剥离）、`gripper.xml`、`gripper_2d.xml`、`gripper_trilinear.xml`、`pinch.xml`、`pulley.xml`、`pour.xml`、`drape.xml`、`flag.xml`、`trampoline.xml`、`surf` 类 `cloth_sdf.xml`、`sand_castle.xml`、`softbox.xml`、`jelly.xml`、`bunny*.xml`（5 个）、`bag.xml`、`bag_hoop.xml`、`basket.xml`、`bowl_sdf.xml`、`floppy.xml`、`hollow_vs_solid.xml`、`mannequin.xml`、`pancake.xml`、`plate.xml`、`poncho.xml`、`poncho_edgeequality.xml`、`quadratic.xml`、`sphere_full.xml`、`sphere_radial.xml`、`sphere_trilinear.xml`、`strain.xml`、`trilinear.xml`、`scene.xml`、`mechanisms/{cantilever,dipper,slidercrank,scene}.xml`。
对应资产（`model/flex/asset/`）：`rj45_body.obj`、`rj45_boot.obj`、`rj45_clip.obj`、`rj45_jack.obj`、`rj45_thumb.obj`、`usbc_plug.obj`、`usbc_tongue.obj`、`usbc_cage.obj`、`usbc_latch_left.obj`、`usbc_latch_right.obj`、`osfp_plug.obj`、`osfp_cage.obj`、`osfp_latch_*.obj`、`bunny.obj`。

`flexcomp` API 入口见 MuJoCo 文档 "Deformable objects"（MuJoCo 3.0 起 `deformable` 组，`flex` 底层 + `flexcomp` 建模层）。

---

## 5. 都不合适 → 开发方向建议（本机 CPU-only 可执行）

**先说结论：没有任何现成评测集能同时满足「柔性体装配 + 测接触力 + CPU + 许可干净」。要走「自建小任务包 + 借评分口径」路线，投入 1–2 天可出第一张表。**

### 方向 A（首选，1 天）：把 MuJoCo `model/flex/rj45.xml` + `usbc.xml` 做成「柔性卡扣插接」对照场景
- 资产现成（Apache-2.0），`mj_loadXML` 直接在 CPU 跑；把 `rj45.xml` 抄进 `benchmarks/nist_atb1/v1/sim/`，`ncon`/穿透用现有 MuJoCo 观测脚本读（v1 已有 EGL offscreen + overlay 管线）。
- 两列：B0 = MuJoCo 默认软接触（调 `solref/solimp` 或 flex 自身接触参数）；V3 = 你的 R3 barrier 力注入（沿用 `scene_panda_peg.xml` 的注入点）。
- 几何缩放把它拉到「mm 级间隙」：按 ATB1 比例缩放到 0.1 mm 等效间隙（缩比后必须重算 `d_min`/`kappa`，并在文档里写明缩比 = 不是物理复现，只做**定性** solver 对照）。
- 观测：插入深度、卡扣偏转、最大穿透、峰值接触力、是否卡死 → 与 v1 的 4 个指标同构，可直接并表。
- **风险**：flex 的接触是 MuJoCo 的软约束，与 B0 的 `solref` 不同源；要在文档里说清「这是 flex 软接触 vs barrier」，不能与刚体 B0 混谈。

### 方向 B（1–2 天，Newton 侧）：同一 RJ45 拓扑用 Newton VBD 跑一列
- 直接用 `python -m newton.examples contacts_rj45_plug`（先测 CPU/Warp 能否 headless 跑通；若需 GPU，改用 `newton/examples/vbd/example_vbd_soft_rigid_contact.py` 这类无渲染例做落点验证）。
- 记录：VBD 默认罚接触（`rigid_soft_contact_use_log_barrier=False`）vs 打开 `rigid_soft_contact_use_log_barrier=True` 的差异 —— 这本身就是一个**很好的小结果**：「同一 Newton 场景里，把刚-软接触从二次罚换成 log-barrier，穿透/插入力如何变」，正好呼应「barrier 胜过软接触」的主命题。
- 引用 `Isaac Lab Deformables` 文档证明 Newton 的 Volume/Surface/Cable 路线是官方支持的（回答「Newton 能不能做柔性体装配」）。

### 方向 C（2–3 天）：自建 weatherstrip / gasket 任务包（填补空白，可发布）
- 几何与评分**照抄 gasket-assembly**（直线槽 + 梯形槽、按端点/中点/半程点分段压入、4 档插入率 + 4 档对齐率），它的 CAD 与真机数据可直接引用来对齐任务定义。
- 物理用 MuJoCo flex 派生：密封条 = `flex`（一维 rod 或薄壳，EPDM 用 `vbd/example_cable_dahl_hysteresis.py` 的 Dahl 迟滞做材料参考）或 Newton `Rod`（bend_stiffness/damping）；槽 = 静态 mesh（可参考 `curved_rods.xml`/`press.xml` 的写法）。
- **必须新增的物理量**（现成基准都没有，正是立题点）：穿透深度、压入力-位移曲线、压入后回弹/保持力、卡滞（jam）判定。
- 命名建议：`soft_seal_insert`（不要叫 weatherstrip-bench，避免暗示 OEM 数据背书）。

### 方向 D：真机锚点（引用用，不做开发）
- AIC cable-insertion（HF 多份 1K–10K 样本，标 apache-2.0，UR5e + sim-to-real + cable-insertion 标签）：真实工作单元线缆插接，可作为「工业界在做什么」的引用；是否带 F/T **UNVERIFIED**，用前先抽查一份 mcap 的 topic。
- gasket-assembly 真机数据（Google Drive）+ CAD：压装任务的真实力/成功分档参考（其力信号 UNVERIFIED）。
- 已有 REASSEMBLE（NIST ATB1）继续做刚体锚点，与柔性体形成「刚体真机 vs 柔性仿真」的双层叙事。

### 不应做的事
- 不要把 WireCraft / GarmentLab / Isaac Lab 当可跑基准写进本机实验计划（Isaac Sim 要 RTX GPU，本机无 CUDA 13）。
- 不要把 SoftGym / DaXBench 写成「柔性体装配基准」——它们是布料/流体/可微操作，会被评审一眼看穿。
- 不要写「Newton 用 barrier 做刚体接触」——源码是罚函数（`soft_contact_ke/kd/mu`），log-barrier 只在粒子/软体侧。

---

## 6. 一句话给主线的判断

**「柔性体装配的开源评测集」这个坑现在是空的：** 顶会新基准（WireCraft）只覆盖 DLO 插接且锁死 GPU；垫圈/密封条只有**真机任务**（gasket-assembly）没有仿真；工业论文（EPDM/weatherstrip/grommet）无开源。所以正确动作不是「找基准」，而是**用 MuJoCo `model/flex/rj45.xml`（CPU、Apache-2.0）搭一个 96 行级别的小对照场景，把 barrier vs flex 软接触 vs Newton VBD（含 `rigid_soft_contact_use_log_barrier` 开关）三列摆出来**，任务定义与评分借 gasket-assembly，真机锚点借 AIC。这样既回答了「Newton 能不能做柔性体装配」，也补上了本机没有柔性体证据的空缺。
