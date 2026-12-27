# 柔性体装配评测集与求解器调研

- 执行日期：2026-12-27（UTC）；本机：WSL、**无 GPU**（`nvidia-smi` 不存在）、`mujoco 4.1.0` + `newton 1.10.0.dev0`（commit `07c59701`）+ `warp 1.20.0` 可在 CPU 跑（见 `FLEX_PROBE_NEWTON.md`）。
- 任务：为「车门密封条 / 密封圈 / gasket 压入槽或门框」找 ① 开源评测集/任务包 ② 含插入/压入任务的可变形体 benchmark ③ 能比 MuJoCo 默认 penalty flex contact 更好的刚-柔接触求解器 ④ 公开的真机数据/视频/论文。
- 方法：`web_search` 约 40 次、`web_extract` 约 25 页、GitHub REST（repo 元数据 / readme / 目录，经 `api.github.com`）、Crossref、Semantic Scholar、arXiv API、Hugging Face datasets API；本地核对 MuJoCo 4.1.0 的 `doc/XMLreference.rst`、`doc/changelog.rst` 与 Newton 源码。
- 纪律：每条事实带 URL；查不到写 **UNVERIFIED**；数字按原文照抄，不换算、不补全。原始快照落在同目录 `raw/`（`readme_*`、`gh_solver_repos.json`、`readme_nv-jonghwan_NewtonVBD_WeatherStrip.md`、`mujoco_warp_ipc.py`、`arxiv_batch_abs.xml` 等）。

---

## 0. 结论速览

1. **「车门密封条 / 密封圈 / gasket 压入槽」的开源仿真 benchmark：0 个。** GitHub 搜 `weatherstrip` 共 10 个仓库，唯一相关是社区参考例 [nv-jonghwan/NewtonVBD_WeatherStrip](https://github.com/nv-jonghwan/NewtonVBD_WeatherStrip)（双机械臂抓取/拉伸/跌落，**不是压入槽**）；`gasket assembly robot` 只命中 CASE 2024 真机项目的代码仓（[SimeonOA/robot_gasket_assembly](https://github.com/SimeonOA/robot_gasket_assembly)，无仿真）；`o-ring assembly robot` / `grommet insertion` / `door seal robot assembly` 均 0 命中；Hugging Face datasets API 搜 `gasket` / `weatherstrip` / `grommet` 返回空数组（[gasket](https://huggingface.co/api/datasets?search=gasket) / [weatherstrip](https://huggingface.co/api/datasets?search=weatherstrip) / [grommet](https://huggingface.co/api/datasets?search=grommet)）；`o-ring` 只返回 1 条无关图像数据集 `sunghuncsa/oring_data_2`（[o-ring](https://huggingface.co/api/datasets?search=o-ring)，本轮未细查）。→ **只能自建**。
2. **能借的「任务定义 + 评分 + 真机数据」只有 CASE 2024 的 [Automating Deformable Gasket Assembly](https://arxiv.org/abs/2408.12593)**（柔性垫圈对齐并压入窄槽，100 次真机试验；项目页 [robot-gasket](https://berkeleyautomation.github.io/robot-gasket/)、代码 [gasket-assembly](https://github.com/BerkeleyAutomation/gasket-assembly) Apache-2.0，UR5 真机、无仿真）；线缆插接一侧有 [WireCraft](https://arxiv.org/abs/2606.18097)（CoRL 2026，Isaac Lab，GPU-only）、[WireFishing-M](https://pmc.ncbi.nlm.nih.gov/articles/PMC12547867/)（CC-BY-4.0，7 种线缆，含触觉/力/视觉）、[VABAR](https://arxiv.org/abs/2611.06881)（Newton，包含 deformable cable insertion，需 NVIDIA GPU）。
3. **刚-柔接触的「0 穿透」路线，本机 CPU 只有一条：Newton VBD 的 Divide-and-Truncate（`rigid_soft_enable_dat`）。** 文档称它让刚-柔接触「free of new penetrations between detections」（[VBD 文档](https://newton-physics.github.io/newton/latest/solvers/vbd.html)，本地 `newton/_src/solvers/vbd/solver_vbd.py:506` 有该开关）；而 Newton 默认的刚-柔 log barrier 在穿透 < r/2 时**不激活**（本机实测，见 `FLEX_PROBE_NEWTON.md`，τ=r/2）。
4. **MuJoCo 4.1 的 `ipc` flag 明确不管「柔性体 vs 运动刚体」**：官方原文是「contacts with moving bodies and with the other geom types keep their constraint rows」（[XMLreference#option-flag-ipc](https://mujoco.readthedocs.io/en/4.1.0/XMLreference.html#option-flag-ipc)）。我们读了 `model/flex/rj45.xml`（[源码](https://github.com/google-deepmind/mujoco/blob/main/model/flex/rj45.xml)）：其中 jack / plug_body / plug_clip / thumb_pad 全是 `flexcomp dim="2"`，board / pusher / thumb 是无关节的 body → 整场接触都落在 ipc 覆盖的 flex-flex / flex-静态几何 范围里，没有运动刚体参与。任何「运动压头/运动槽」在 4.1 都会回到普通约束。要按 flex 单独开关需升到 4.2.0 的 per-flex [`flex/contact ipc`](https://github.com/google-deepmind/mujoco/releases/tag/4.2.0)（`mjModel.flex_ipc`）；MuJoCo Warp 也已有同名实现 [`ipc.py`](https://github.com/google-deepmind/mujoco_warp/blob/main/mujoco_warp/_src/ipc.py)（docstring："Barrier-free augmented Lagrangian contact for 2D flexes (mj_ipc)… Matches MuJoCo C engine_ipc.c"）。
5. **真机资料有、数据没有**：车门密封条机器人装配的公开材料是 TU/e 硕士论文（2016，[research.tue.nl](https://research.tue.nl/en/studenttheses/robotic-assembly-of-weatherstrips)）、Fraunhofer IPA+3M 的「机器人铺自粘车门密封条」（[2008](https://publica.fraunhofer.de/documents/N-77550.html)、[2007](https://publica.fraunhofer.de/documents/N-67012.html)）、KITECH 2026 会议论文（[DBpia](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12940321)）、Ford 车间报道（[fromtheroad.ford.com](https://www.fromtheroad.ford.com/img/en/articles/2024/how-ford-robot-helpers-ensure-each-ranger-door-is-weatherproof)）与 3M 视频（[YouTube](https://www.youtube.com/watch?v=fI7H595ZnIM)）；**均无公开力/位姿数据**（UNVERIFIED→未见）。

---

## 1. 柔性体装配评测集 / 任务包

| 名称 | 链接 | 许可 | 仿真器 / 依赖 | 场景 | 能否用于车门密封条 | 备注 |
|---|---|---|---|---|---|---|
| **gasket-assembly**（Automating Deformable Gasket Assembly, CASE 2024） | [arXiv 2408.12593](https://arxiv.org/abs/2408.12593) / [项目页](https://berkeleyautomation.github.io/robot-gasket/) / [仓库](https://github.com/BerkeleyAutomation/gasket-assembly)（代码仓 [SimeonOA/robot_gasket_assembly](https://github.com/SimeonOA/robot_gasket_assembly)） | Apache-2.0（API `license=Apache-2.0`） | **无仿真**：真机 UR5 + 顶置相机；CAD + 真机数据 | 柔性垫圈对齐并压入直线/梯形窄槽，长时程、高精度；100 次真机试验，Binary+ 算法直线槽 10/10，学习策略用 250 条人遥操作示范 | **不能**直接做仿真对照（无仿真器接口）；**能**借任务定义、4 档插入/对齐评分、CAD 与真机数据 | 是否含力/阻抗信号：页面与摘要均未提 **UNVERIFIED**（前轮读 README 未见 force 字样） |
| **etf_robotics_aic** | [GitHub](https://github.com/etf-robotics/etf_robotics_aic) | BSD-3-Clause（API） | Isaac Lab 环境（UR5e SFP 线缆插接）+ 模仿学习（ACT / Diffusion Policy） | 线缆插接（SFP），Isaac Lab 环境 + IL | 否（DLO 线缆；Isaac/GPU） | 1 star，2026-07 push，小体量任务包 |
| **AIC — AI for Industry Challenge（cable insertion）** | [intrinsic.ai](https://www.intrinsic.ai/events/ai-for-industry-challenge) | 数据样例标 apache-2.0（前轮查 HF 样例） | Gazebo 仿真 + 真机 workcell 遥操作（ROS 2 `.mcap`） | 线缆/连接器插入端口 | 否（线缆插接，真机数据锚点） | mcap 是否含 F/T **UNVERIFIED** |
| **WireFishing-M** | [PMC12547867](https://pmc.ncbi.nlm.nih.gov/articles/PMC12547867/) / [Mendeley Data](https://data.mendeley.com/datasets/64dsrcnhst) | CC-BY-4.0（PMC 页面明写） | 真机：Franka Panda 7-DOF + Allegro 手 + DIGIT 触觉 + 三路 RGB；ROS Melodic | 7 种线缆插入透明 L 形 PVC 管；每条 trial 数千帧，含触觉/RGB/关节/位姿/力 | 否（DLO 插接，**真机多模态数据锚点**） | 摘要称「one of the first multimodal benchmarks for deformable cable insertion」；成功标签为人工二值 |
| **VABAR**（Variational Automation Benchmark for Agentic Robotics） | [arXiv 2611.06881](https://arxiv.org/abs/2611.06881) / [仓库](https://github.com/BerkeleyAutomation/VABAR) | Apache-2.0（代码） | **Newton** + RoboSimStudio；**需 Linux + NVIDIA GPU** | 6 类任务 × 2 难度 × 30 实例：tool sorting / tool hanging / gear meshing / syringe packing / **cable insertion** / **cable routing** | 否（线缆类；GPU-only） | 仓库称含 33 个技能与 deformable cable 技能包；用 Newton 后端，是「Newton 做柔性线缆装配基准」的现成引用 |
| **NIST ATB2 / ATB3 + RGMC 制造赛道**（含柔性件） | [Frontiers 2022](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2022.999348/full) / [PMC9720326](https://pmc.ncbi.nlm.nih.gov/articles/PMC9720326/) | 论文 CC-BY 4.0 | 真机 task board（非仿真） | ATB2：套环/皮带轮、柔性件、皮带穿轮与张紧；ATB3：**线束**（audio jack / ethernet / SATA 排线）插入固定卡扣并布线；RGMC 制造业赛道含 Belt Drive + Wire Harness 象限 | 否（线束/皮带，无 weatherstrip） | 有真实人工拆装计时表；论文称将建 MOAD 数据集；本项目 ATB1 真机锚点同源 |
| **NIST MOAD / MOADv2**（Manufacturing Objects & Assemblies Dataset） | [robot-manipulation.org/nist-moad](https://www.robot-manipulation.org/nist-moad) / [pgavriel/MOADv2](https://github.com/pgavriel/MOADv2) | **未声明**（API `license=null`）→ 引用/再分发前需确认 | 纯数据：RGB、NeRF 点云、RealSense 点云、mesh（ATB1–4 零件） | NIST ATB 组件扫描与几何 | 否（ATB 刚体零件；可借 collect/scan 流程） | ATB1–4 零件数据；是否含柔性件 **UNVERIFIED** |
| **PreFrontier egocentric 工业数据集**（gaskets & seals / grommets / harness crimping） | [fitting-gaskets-and-seals-on-assemblies](https://prefrontier.ai/datasets/fitting-gaskets-and-seals-on-assemblies) | `commercial_research`（页面 JSON 字段） | 纯视频（第一视角、头戴相机、印度工厂 8–12 h 班次），1000 小时 | 「fitting gaskets and seals on assemblies」；同系列还有「fitting rubber grommets into panel cutouts」「crimping connectors onto wire harnesses」 | 覆盖面最接近（gasket/seal 装配），但**无仿真、无力、需付费许可** | 页面写 "Ready-to-train" 但未见下载公开样本；可作「产业界有真实工序」的引用 |
| **nv-jonghwan/NewtonVBD_WeatherStrip**（社区参考例） | [GitHub](https://github.com/nv-jonghwan/NewtonVBD_WeatherStrip) | Apache-2.0 | Newton VBD（`SolverVBD`，Rod）+ `SolverMuJoCo`（MuJoCo Warp GPU 后端）+ `SolverCoupledADMM`；Isaac Lab GUI | 双 FANUC CRX-10iA/L 抓取 3 条**闭合椭圆车门密封条**（64 rod 段、20 mm 外径、0.40 kg/条），抬升→拉伸→松弛→释放跌落；**无压入槽** | 不是压入槽任务；但**是唯一公开的「车门密封条 + Newton VBD」可跑资产/参数参考** | 0 star、个人仓库（2026-09 建），README 自述非 EPDM 标定数字孪生、非训练环境；接触 margin 1 mm / gap 2 mm、contact stiffness 50k→5k N/m 以抑抖；**需 CUDA GPU**（测试机 RTX 6000 Ada） |
| **O-ring / seal ring 装入槽、grommet 压装的评测集/任务包** | — | — | — | — | — | **未找到（UNVERIFIED）**：GitHub `o-ring assembly robot`、`grommet insertion`、`door seal robot assembly` 均 0 命中；HF 数据集无；仅工业论文与专利（见 §4） |

---

## 2. 可变形体 benchmark（含插入/压入任务者优先）

| 名称 | 链接 | 许可 | 仿真器 / 依赖 | 场景（类型） | 能否用于车门密封条 | 备注 |
|---|---|---|---|---|---|---|
| **WireCraft**（CoRL 2026） | [arXiv 2606.18097](https://arxiv.org/abs/2606.18097) / [项目页](https://chongyuzhu.com/wirecraft/) / [仓库](https://github.com/DORLR/WireCraft) | BSD-3-Clause（API） | Isaac Lab 2.2.1 + Isaac Sim 4.5 / 5.1；线缆用铰接杆与 FEM 两种模型 | **DLO 线缆类**：连接器插入（对齐 socket、插入到位）、卡扣走线（clip routing）、槽内就位（channel seating） | 否（线缆非密封条；Isaac Sim 需 RTX GPU） | 项目页：特权状态策略在代表性设置 >82% 成功率；图像策略在 reach→insert 间掉点；有真机 UR5 轨迹（LeRobot v3.0）与腕部 F/T demo 脚本（[demo_ft_sensor.py](https://github.com/DORLR/WireCraft/blob/main/scripts/wirecraft/demo_ft_sensor.py) 存在，6066 B） |
| **DLO-Lab**（ICML 2026） | [arXiv 2606.04206](https://arxiv.org/abs/2606.04206) / [仓库](https://github.com/UMass-Embodied-AGI/DLO-Lab) / [项目页](https://dlo-lab-26.github.io/) | Apache-2.0（API） | Genesis（可微，默认 GPU 后端） | **DLO 绳/索类**：coiling / gathering / lifting / separation / slingshot / unknotting / wiring_post / wrapping | 否（无插入任务） | 8 任务均非装配；「wiring_post」是绕柱 |
| **SoftGym**（CoRL 2020） | [arXiv 2011.07215](https://arxiv.org/abs/2011.07215) / [仓库](https://github.com/Xingyu-Lin/softgym) | BSD-3-Clause（API） | PyFlex / NVIDIA Flex（PBD 粒子，GPU 专属） | **布/绳/液体类**：布料折叠、展平、绳索、倒水等 | 否 | 许可与星数经 API；任务清单细节本轮未重核（前轮读 README 失败 → 细节 UNVERIFIED） |
| **DaXBench**（ICLR 2023 Oral） | [arXiv 2210.13066](https://arxiv.org/abs/2210.13066) / [仓库](https://github.com/AdaCompNUS/DaXBench) | Apache-2.0（API） | 自研可微物理（JAX） | **塑性/布/绳类**：倒液、擦绳、折衣、弹塑性雕塑 | 否 | 2023 后无更新（push 2023-11） |
| **GarmentLab**（NeurIPS 2024） | [GitHub](https://github.com/GarmentLab/GarmentLab) | **未声明**（API `license=null`） | Isaac Sim 4.0 + PBD 与 FEM | **服装类**：20 任务 / 5 组，服装-服装、服装-人体 | 否（无插入/装配） | 193 star，2025-03 push |
| **RoboFolDeX** | [arXiv 2609.10243](https://arxiv.org/abs/2609.10243) | 论文（arXiv） | 真机数据；主任务是 garment folding | **服装类**：长时程真机折叠 | 否 | 2026-09；真机 benchmark |
| **FabricBench** | [arXiv 2611.31577](https://arxiv.org/abs/2611.31577) | 论文（arXiv） | **Newton**（开源求解器）+ 双向力耦合；6 任务（garment/silk/bag）、10,000 资产 | **布/袋类** | 否 | 证明 Newton 可跑布料 benchmark；是否含插入 **UNVERIFIED** |
| **SoftVTBench** | [arXiv 2608.18701](https://arxiv.org/abs/2608.18701) | 论文（arXiv） | 视触觉数据集 + benchmark；4,000 条专家演示、50+ 资产（体积可变形体 + 刚性孪生） | **体积可变形体类** | 否 | 摘要未见插入/压入任务（UNVERIFIED） |
| **HandsOn** | [arXiv 2610.26765](https://arxiv.org/abs/2610.26765) | 论文（arXiv） | 仿真平台：5 机械臂、6 灵巧手、约 200 个刚体/关节/可变形资产，66 任务 | 含「deformable manipulation」子集 | 否（未见装配/插入） | 18,000 条人类演示 |
| **Clothes Hanger Insertion（instrumented IL）** | [arXiv 2605.23847](https://arxiv.org/abs/2605.23847) | 论文（arXiv）；数据集「available on Zenodo」，URL 本轮未取到 → **UNVERIFIED** | 真机；180 条遥操作示范 | **服装类插入任务**（把衣物挂上衣架一类） | 否（非密封条；但是少见的「可变形物插入」真机任务） | 文中引用 [RoboHanger, RA-L 2025]（hanger insertion for diverse garments） |
| **（未发现）seal / gasket / weatherstrip 类可变形 benchmark** | — | — | — | — | — | 检索见 §0、§1 末行：没有开源仿真任务包，只有真机数据/论文（§4） |

---

## 3. 刚-柔接触求解器 / 接触模型

| 名称 | 链接 | 开源? | 引擎 / 语言 | 刚-柔? | 穿透保证? | CPU? | 备注 |
|---|---|---|---|---|---|---|---|
| **MuJoCo 4.1 `ipc` flag**（现状基线之上） | [XMLreference#option-flag-ipc](https://mujoco.readthedocs.io/en/4.1.0/XMLreference.html#option-flag-ipc) / [仓库](https://github.com/google-deepmind/mujoco) | 是（Apache-2.0） | MuJoCo C 引擎（+ Python 绑定） | **部分**：仅 dim-2 flex ↔ 静态 plane/sphere/capsule/box/mesh，以及两个受支持 flex 之间；**与运动刚体接触仍保留普通约束行** | **有（限覆盖的 pair）**：barrier-free augmented-Lagrangian 外层 + 每步提交位置经 CCD 验证 intersection-free，「flex contact cannot tunnel」 | **是** | 3.14.0 引入（当时无摩擦，[changelog](https://mujoco.readthedocs.io/en/4.1.0/changelog.html)）；4.1.0 起支持 `solver=Newton`（另 `CG`），`condim>=3` 时为 lagged Coulomb 摩擦。固定参数：检测带 3 mm、rest gap 1 mm、收敛速度 0.05 m/s、假定米制+mm 厚 flex；要求 `discrete` 积分器、不能用 PGS；`mj_getState/setState` 不能完整保存其状态；`qacc` 语义在 2D flex 模型下变化 |
| **MuJoCo 4.2 per-flex IPC** | [4.2.0 release notes](https://github.com/google-deepmind/mujoco/releases/tag/4.2.0) / [docs anchor `flex-contact-ipc`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#flex-contact-ipc) | 是（Apache-2.0） | 同上 | 同上（按 flex 逐个 `ipc` 开关，`mjModel.flex_ipc`） | 同上 | 是 | 4.2.0（2026-12-16）；要给单个 flex 开关必须升 4.2（4.1 是 model-wide） |
| **MuJoCo Warp `ipc.py`** | [ipc.py](https://github.com/google-deepmind/mujoco_warp/blob/main/mujoco_warp/_src/ipc.py) / [文档模块页](https://mujoco.readthedocs.io/en/latest/_modules/mujoco_warp/_src/ipc.html) | 是（Apache-2.0） | Warp / CUDA（Python） | 同 C 引擎（docstring："Barrier-free augmented Lagrangian contact for 2D flexes (mj_ipc)… Matches MuJoCo C engine_ipc.c"） | 同（CCD + AL；pair 支持范围 **UNVERIFIED**） | 否（GPU） | 与 C 引擎同构的 GPU 端实现 |
| **MuJoCo flex 默认 penalty / passive 接触**（对照列） | [XMLreference#flex-contact-passive](https://mujoco.readthedocs.io/en/4.1.0/XMLreference.html#flex-contact-passive) / [modeling#deformable-objects](https://mujoco.readthedocs.io/en/stable/modeling.html#deformable-objects) | 是（Apache-2.0） | MuJoCo C | **是**（flex ↔ 任意 geom/mesh，含运动刚体） | **否**（软约束/罚）；4.1.0 起 passive 接触也处理运动/mocap 刚体（[changelog](https://mujoco.readthedocs.io/en/4.1.0/changelog.html) item 11） | 是 | 正是 `ipc` flag 不覆盖的那类 pair 的现状路径 |
| **IPC 参考实现**（Li et al. 2020, SIGGRAPH） | [项目页](https://ipc-sim.github.io/) / [仓库](https://github.com/ipc-sim/IPC) / [DOI 10.1145/3386569.3392425](https://doi.org/10.1145/3386569.3392425) | 是（MIT，API） | C++（Eigen；`build.py`） | **部分**：可变形体（tet/壳）↔ 障碍物/脚本化运动边界；**不含**铰接刚体/机器人动力学 | **有**（intersection- and inversion-free；`dHat` 默认 = 场景包围盒对角线的 1e-3） | 是 | 参考实现，最后 push 2024-03；714 star |
| **ipc-toolkit** | [ipctk.xyz](https://ipctk.xyz/) / [GitHub](https://github.com/ipc-sim/ipc-toolkit) | 是（MIT，API） | C++ + Python（`pip install ipctk`） | **工具库，不是求解器**：BarrierPotential / CollisionMesh / CCD / 距离；刚体、仿射体支持只在 open PR [#184](https://github.com/ipc-sim/ipc-toolkit/pull/184) | 提供 barrier + CCD 原语；最终是否无穿透取决于宿主求解器 | 是 | README 自述 "does not include any physics or solvers"，推荐搭配 PolyFEM |
| **Codim-IPC (C-IPC)**，SIGGRAPH 2021 | [项目页](https://ipc-sim.github.io/C-IPC/) / [arXiv 2012.04457](https://arxiv.org/abs/2012.04457) / [GitHub](https://github.com/ipc-sim/Codim-IPC) | 是（Apache-2.0，API） | C++ | **可变形**：codim-0/1/2/3（体/壳/杆/点）任意组合 + 摩擦接触；是否含刚体动力学 **UNVERIFIED**（摘要与项目页未提 rigid） | **有**（interpenetration-free；壳/杆中面距离有严格 offset 保证） | 是 | 253 star；对「壳/杆密封条」几何最合适的一支 IPC |
| **Rigid-IPC**，SIGGRAPH 2021 | [项目页](https://ipc-sim.github.io/rigid-ipc/) / [GitHub](https://github.com/ipc-sim/rigid-ipc) | 是（MIT，API） | C++ | **否**（只做刚体-刚体，intersection-free rigid body dynamics） | 有（刚-刚） | 是 | 194 star，push 2026-11；可作刚性侧参照，不能做柔体 |
| **PolyFEM** | [contact 文档](https://polyfem.github.io/details/contact) / [GitHub](https://github.com/polyfem/polyfem) | 是（MIT，API） | C++（可选 Python 表达式） | **可变形 FEM**：体/壳 ↔ 障碍物（可规定运动）；自由刚体动力学 **UNVERIFIED** | **有**（用 IPC，经 ipc-toolkit；见文档原文 "PolyFEM uses IPC to handle contacts"） | 是 | 645 star；教程含「Screwing a Bolt into a Nut」等接触算例 |
| **libuipc（Unified IPC）** | [GitHub](https://github.com/spiriMirror/libuipc) / [文档](https://spirimirror.github.io/libuipc-doc/) | 是（Apache-2.0，API） | C++20 + CUDA；Python 包 `pyuipc`（`pip install pyuipc`，Py 3.10–3.14，CUDA 12.8 wheels） | **是**：刚体（ABD）/软体/布/绳/流体统一求解 + 强耦合，含关节 | **有**（IPC：barrier + 线搜索 CCD；v1.0.0 2026-11-29 含刚/柔/布/杆同解） | **否**（README：fully-parallel CUDA backend，需兼容 NVIDIA 驱动） | 401 star；AL-IPC 由 Genesis AI 贡献入主干 |
| **Genesis World IPC coupler** | [IPC coupler 文档](https://genesis-world.readthedocs.io/en/v1.3.0/user_guide/theory/couplers/ipc_coupler.html) / [仓库](https://github.com/Genesis-Embodied-AI/genesis-world) | 是（Apache-2.0，API） | Python 引擎；经 `pyuipc`/`libuipc` | **是**：FEM 体、布（FEM 壳）、刚体按 ABD 进入 IPC；`coup_type` = `two_way_soft_constraint` / `external_articulation` / `ipc_only`，支持浮基/固定基机械臂耦合 | **有**（文档："contact that stays intersection-free… barrier term grows without bound"） | **矛盾，UNVERIFIED**：Genesis 文档写 `pyuipc` 支持 "CPU or an NVIDIA GPU"（x86 Linux/Windows），libuipc README 自称 CUDA backend → 需 `python -m uipc doctor` 实测 | `contact_d_hat` 必须与网格尺度匹配（三角形小于 barrier 距离会触发 thickness violation）；示例 [ipc_objects_falling.py](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/examples/IPC_Solver/ipc_objects_falling.py) |
| **AL-IPC / Barrier-free**（Zheng, Luo, Li；TOG 2026） | [项目页](https://simulation-intelligence.github.io/barrier-free/) / [arXiv 2512.12151](https://arxiv.org/abs/2512.12151) / [代码（libuipc AL-release 分支）](https://github.com/wiso-enoji/libuipc/tree/AL-release/apps/AL_examples) | 是（代码在 libuipc 分支，仓库 Apache-2.0） | C++ / CUDA（libuipc） | **是**（弹性体 ↔ 运动边界；与机器人关节耦合 **UNVERIFIED**） | **有**（penetration-free；用增广拉格朗日二阶约束优化替代 log barrier，避免 TOI locking） | **否**（GPU） | 与 MuJoCo `ipc` 的「barrier-free AL」同源思路，可引作方法依据 |
| **Newton VBD（SolverVBD）** | [VBD 文档](https://newton-physics.github.io/newton/latest/solvers/vbd.html) / [仓库](https://github.com/newton-physics/newton) / [SolverVBD API](https://newton-physics.github.io/newton/latest/api/_generated/newton.solvers.SolverVBD.html) | 是（Apache-2.0，API） | Python / Warp（CPU 或 GPU） | **是**：刚体-粒子（rigid-soft）接触；`integrate_with_external_rigid_solver=True` 时对粒子单向施加刚-柔接触 | **默认否**：`soft_contact_ke/kd/mu` 罚接触；`rigid_soft_contact_use_log_barrier=True` 的 log barrier **仅在穿透 > r/2 时启用**（本机实测 `FLEX_PROBE_NEWTON.md`）。**可选 `rigid_soft_enable_dat=True`（Divide and Truncate）**：文档称使刚-柔接触 "free of new penetrations between detections"，默认对刚体轨迹采样检查，`rigid_soft_dat_use_interval_arithmetic` 可改区间验证 | **是**（本机实测 VBD CPU 可跑，~1.2 s/帧量级） | DAT 的保证只覆盖「检测时分离、且在查询半径内」的 pair；`rigid_soft_enable_dat` 需 solver-owned collision pipeline（`contacts=None` 调用形式），且与外部刚体求解器不兼容（`solver_vbd.py:3156-3162`）。论文：Divide and Truncate，SIGGRAPH 2026，[arXiv 2604.15513](https://arxiv.org/abs/2604.15513) |
| **Zhao & Choo：embedded interface 的 barrier 法** | [arXiv 2107.05814](https://arxiv.org/abs/2107.05814) / [DOI 10.1016/j.cma.2022.114820](https://doi.org/10.1016/j.cma.2022.114820) | **未找到公开代码**（UNVERIFIED） | 有限元方法论文（嵌入界面；无库/引擎） | **否**（是有限元内界面上的摩擦接触，不是机器人刚-柔装配引擎） | **有**（摘要：free of inter-penetration，且不增加自由度、不引入病态矩阵） | n/a（算法论文；未提供实现） | CMAME 393:114820（2022），作者 Zhao, Choo, Jiang, Li, Jiang, Soga |
| **Drake hydroelastic / compliant contact**（对照） | [Hydroelastic 用户指南](https://drake.mit.edu/doxygen_cxx/group__hydroelastic__user__guide.html) / [Compliant contact](https://drake.mit.edu/doxygen_cxx/group__compliant__contact.html) | 是（BSD-3-Clause） | C++ | **否**（名义刚体 + 可压缩软层/软几何，不是可变形体） | **否**（明确允许轻微穿透："nominally rigid bodies are allowed to penetrate slightly"） | 是 | 用来说明「compliant contact 类方法都允许穿透」 |
| **Isaac Lab Deformables（PhysX FEM）**（对照） | [文档](https://isaac-sim.github.io/IsaacLab/develop/source/concepts/deformables.html) | 仓库许可 API 返回 NOASSERTION → **UNVERIFIED** | Isaac Sim/PhysX；Isaac Lab（GPU） | 是（Volume/Surface/Cable，Newton 后端亦支持） | **未见穿透保证**（无 CCD/barrier 文档；UNVERIFIED） | 否 | 作为「MuJoCo 默认同类」的 GPU 对照 |

**MuJoCo 4.1 `ipc` 的边界（对本题最要紧，逐条抄自官方文档）**
- 仅支持 dim-2 flex；flex 与静态 plane/sphere/capsule/box/mesh 以及两 flex 之间的接触由该模式求解，**碰撞管线不再生成这些接触对**；「contacts with moving bodies and with the other geom types keep their constraint rows」→ **软体 vs 运动刚体 / 运动压头在 4.1 不做 0 穿透**。
- 固定尺度：检测带 3 mm、rest gap 1 mm、收敛速度 0.05 m/s；文档假定「米制模型 + 毫米厚 flex」。对 0.104 mm 级间隙，这些是硬编码常数（要改只能改源码或用 4.2 的 per-flex 加缩比几何）。
- 求解器：必须 `discrete` 积分器；`solver` 只能是 Newton（默认）或 CG，不能 PGS；不能与 `fwdinv`/`sleep` 同用；`condim>=3` 有各向同性 lagged Coulomb 摩擦（`1e-3` m/s 以下正则化），扭转/滚动摩擦不建模。
- 状态：跨步保存接触乘子，`mjtState` 不覆盖 → `mj_getState/setState` 不能完整复现；模型含 2D flex 时 `mj_forward` 跳过约束阶段，`qacc` 语义变化；逆动力学不支持。
- 版本：3.14.0 引入（无摩擦）；4.1.0 支持 Newton 求解器与 `condim>=3` 摩擦；4.2.0 加 per-flex `<contact ipc>`（`mjModel.flex_ipc`）并让 MuJoCo Warp 同步（[4.2.0 release](https://github.com/google-deepmind/mujoco/releases/tag/4.2.0)）。

---

## 4. 车门密封条装配的公开论文 / 数据（题目 + URL）

**车门密封条（weatherstrip / door seal）机器人装配**
- B.M. Bastings, **"Robotic Assembly of Weatherstrips"**, TU/e 硕士论文, 2016（导师 D. Kostic / H. Nijmeijer）：[research.tue.nl 记录](https://research.tue.nl/en/studenttheses/robotic-assembly-of-weatherstrips) / [PDF](https://assets.w3.tue.nl/w/fileadmin/content/faculteiten/wtb/Onderzoek/Onderzoeksgroepen/Dynamics_and_Control/Master_reports/Bastings_DC_2016.017.pdf)（PDF 本轮提取为空 → 内容细节 **UNVERIFIED**）。
- A. Verl, D. Fritsch, M. Naumann, T. Ledermann, **"Roboter verlegen Türdichtungen in der Automobilindustrie – Entwicklung eines Werkzeugs zum automatisierten Verlegen selbstklebender Türdichtungen"**, Robotik 2008（Fraunhofer IPA + 3M Deutschland；传感器调节的机器人工具，铺自粘车门密封条；摘要提到此前是人工用橡胶锤把带金属卡条的密封条敲到车身法兰上）：[publica.fraunhofer.de N-77550](https://publica.fraunhofer.de/documents/N-77550.html)。
- T. Ledermann, **"Flexibel automatisierte Montage von selbstklebenden Dichtungsprofilen"**, 2007（同 3M + Fraunhofer IPA 线）：[publica.fraunhofer.de N-67012](https://publica.fraunhofer.de/documents/N-67012.html)。
- TU/e, **"Toleranzausgleich für ein Werkzeug zur Montage von Kfz-Türdichtungen"**（车门密封条装配工具的公差补偿）：[research.tue.nl](https://research.tue.nl/nl/publications/6e966008-d0c6-4730-a396-a8111e2a1ec5)。
- 이혁진 等（KITECH），**"웨더스트립 파지 및 조립을 위한 비전 기반 협동로봇 제어 공정"（Vision-based collaborative robot control process for weatherstrip picking and assembly）**, 韩国生产制造学会 2026 春季学术大会, p.347：[DBpia](https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12940321)（YOLOv8+RGB-D 选抓取目标、CNN 姿态分类、多相机位姿修正；无公开数据）。
- Ford, **"How Ford's Robot Helpers Ensure Each Ranger Door is Weatherproof"**（2024，Ranger 车门密封条自动化车间报道）：[fromtheroad.ford.com](https://www.fromtheroad.ford.com/img/en/articles/2024/how-ford-robot-helpers-ensure-each-ranger-door-is-weatherproof)；配套报道 [carmag.co.za](https://www.carmag.co.za/news/industry-news/how-man-and-machine-build-the-ford-rangers-doors)。
- **3M Primary Body Seal Robotic Application**（3M 机器人在车身铺密封条的视频）：[YouTube](https://www.youtube.com/watch?v=fI7H595ZnIM)。
- 中国工业应用文章 **《车门密封条机器人自动滚压粘接技术应用》**：[AI汽车网](https://auto.jgvogel.cn/c/2020-09-22/1058252.shtml)（应用报道，非论文）。
- 专利（可作工业实现证据，非数据）：[US 4,760,636](https://patents.justia.com/patent/4760636)（door weather stripping 安装机器人）、[US 5,201,106](https://patents.justia.com/patent/5201106)、[US 8,649,903](https://patents.justia.com/patent/8649903)（automated seal installation）、[US 12,466,247](https://patents.justia.com/patent/12466247)、[WO2024136234A1](https://patents.google.com/patent/WO2024136234A1/en)。

**垫圈 / O 形圈 / 环形弹性件装配（最接近的同构真机工作）**
- **"Automating Deformable Gasket Assembly"**, CASE 2024：[arXiv 2408.12593](https://arxiv.org/abs/2408.12593)（柔性垫圈压入窄槽；4 方法对比、100 次真机试验）。
- **"Human-based framework for the assembly of elastic objects by a dual-arm robot"**, ROBOMECH Journal 4:20, 2017（双机械臂把橡皮筋/硅胶 O 形圈装入圆柱）：[Springer](https://link.springer.com/article/10.1186/s40648-017-0088-0)。
- I.G. Ramirez-Alpizar, K. Harada, E. Yoshida, **"A simple assembly planner for the insertion of ring-shaped deformable objects"**, Assembly Automation, 2018（[DOI 10.1108/aa-12-2016-181](https://doi.org/10.1108/aa-12-2016-181)）；[PDF](https://staff.aist.go.jp/e.yoshida/papers/Ixchel2017_AssemblyAuto.pdf)。另 **"Motion planning for dual-arm assembly of ring-shaped elastic objects"**, Humanoids 2014（[DOI 10.1109/humanoids.2014.7041423](https://doi.org/10.1109/humanoids.2014.7041423)）。
- Monguzzi 等, **"Flexible robotic strategy for the assembly of ring-shaped elastic objects"**, Procedia Computer Science, 2022（[DOI 10.1016/j.procs.2022.01.236](https://doi.org/10.1016/j.procs.2022.01.236)）；[Polimi PDF](https://re.public.polimi.it/retrieve/handle/11311/1203137/706629/ISM_Monguzzi_et_al_2022.pdf)。
- **"High-Speed Ring Insertion by Dynamic Observable Contact Hand"**, ICRA 2019：[DOI 10.1109/icra.2019.8794120](https://doi.org/10.1109/icra.2019.8794120)。
- Fraunhofer, **"Robotized assembly of O-ring seals. Bin-picking, handling and flexible joining into different groove contours"**：[publica 315236](https://publica.fraunhofer.de/handle/publica/315236)；**"Industrieroboter als Fuegehilfe – Flexible Automatisierung der Montage von O-Ringen"**：[publica 175902](https://publica.fraunhofer.de/handle/publica/175902)。
- **"An end effector for automatic assembly of seals by an industrial robot"**（早期工业实现）：[Springer](https://link.springer.com/article/10.1007/bf02601453)。

**邻近的汽车柔性件 / 长柔性件装配（真机，可引作场景动机）**
- **"Application of artificial neural networks in force-controlled automated assembly of complex shaped deformable components"**, Procedia CIRP 2019（汽车**轮拱内衬**，力/位姿控制 + ANN 估计装配偏差）：[DOI 10.1016/j.procir.2019.02.027](https://doi.org/10.1016/j.procir.2019.02.027)。
- **"On the perception and handling of deformable objects – A robotic cell for white goods industry"**, RCIM 2022：[DOI 10.1016/j.rcim.2022.102358](https://doi.org/10.1016/j.rcim.2022.102358)（白色家电；是否含门封条 **UNVERIFIED**）。
- Y. Qin 等, **"Dual-arm Mobile Manipulation Planning of a Long Deformable Object in Industrial Installation"**, RA-L 2023（双臂人形机器人把长柔性件穿过滚轮）：[PDF](https://yiliqin.github.io/assets/paper/ral2023_dual.pdf)。
- **"LLM-driven symbolic planning and hierarchical imitation learning for long-horizon deformable object assembly"**, RCIM 2026：[DOI 10.1016/j.rcim.2025.103096](https://doi.org/10.1016/j.rcim.2025.103096)（任务细节/是否含密封条 **UNVERIFIED**）。
- **"D-PaDY: Robot Co-worker in the Door Assembly Line"**, SICE 2016：[DOI 10.9746/sicetr.52.94](https://doi.org/10.9746/sicetr.52.94)（车门装配线协作机器人；是否涉及密封条 **UNVERIFIED**）。

**明确没有的东西**：公开的「车门密封条 / 密封圈压入」**力-位姿轨迹数据集**或**仿真 benchmark**（GitHub/arXiv/HF 检索均无；见 §0、§1 末行）→ **UNVERIFIED → 视为不存在**。

---

## 5. 对「车门密封圈装配」下一步能做什么（基于上面查到的）

1. **先承认空白、自建 `soft_seal_insert`（1–2 天出第一张表）。** 没有公开 benchmark（§0 第 1 条）；任务定义与评分直接借 CASE 2024 的 gasket-assembly（[arXiv 2408.12593](https://arxiv.org/abs/2408.12593)：直线 + 梯形槽，按其「分段压入 + 4 档插入率 × 4 档对齐率」评分；评分细则来自前轮读项目页，本轮未重核 → 细节 UNVERIFIED），几何资产可直接参考其 CAD（[项目页](https://berkeleyautomation.github.io/robot-gasket/)）；材料/段数参数借 [NewtonVBD_WeatherStrip](https://github.com/nv-jonghwan/NewtonVBD_WeatherStrip)（64 段 rod、20 mm 外径、0.40 kg、bend 1.20 N·m/rad），但要在文档里写明「1D rod 不做截面压缩，≠ 空心泡管/唇边的真实压入」（该 README 自己承认这一点）。
2. **摆三列对照，并把 MuJoCo 的边界当结果写出来。** ① MuJoCo 4.1 默认 flex 软接触（[flex-contact-passive](https://mujoco.readthedocs.io/en/4.1.0/XMLreference.html#flex-contact-passive)）；② MuJoCo 4.1 `ipc`：只在「flex ↔ 静态槽/静态压头」时给 0 穿透，把压头改为运动刚体后按文档会退回普通约束行（[原文](https://mujoco.readthedocs.io/en/4.1.0/XMLreference.html#option-flag-ipc)）——这是一条可发表的否定结果；想做「按 flex 开关 / 4.2 行为」再升 4.2.0 测 [`flex/contact ipc`](https://mujoco.readthedocs.io/en/stable/XMLreference.html#flex-contact-ipc)；③ Newton VBD：默认罚 → 开 log barrier（先把粒子半径压到 ≤ 2×目标穿透，理由见 `FLEX_PROBE_NEWTON.md`）→ 开 `rigid_soft_enable_dat`（[VBD 文档](https://newton-physics.github.io/newton/latest/solvers/vbd.html)）。
3. **若要「运动刚体 vs 柔性体」的 0 穿透：本机只有 Newton DAT 一条 CPU 路。** 若要 IPC 的强保证，走 [Genesis World IPC coupler](https://genesis-world.readthedocs.io/en/v1.3.0/user_guide/theory/couplers/ipc_coupler.html)（`pyuipc`/libuipc，刚体 ABD + FEM + 布，`contact_d_hat` 按网格尺度设）；但本机无 GPU、`pyuipc` 需要 CUDA 12.8 轮子与 NVIDIA 驱动（[libuipc README](https://github.com/spiriMirror/libuipc)），且 Genesis 文档「CPU 或 GPU」与 libuipc README「CUDA backend」冲突 → 先在能上 GPU 的机器上 `python -m uipc doctor` 实测再决定（本轮 UNVERIFIED）。
4. **指标口径照 ATB1 扩展**：最大穿透（用 flex 顶点/粒子到槽三角面的几何距离自算，不要拿 `mj_contactForce` 代替）、压入力-位移曲线峰值、压入后保持/回弹、卡滞（jam）判定、CPU 步时；同时报接触模型与求解器设置（`solref/solimp` 或 `soft_contact_ke`、`dhat`/`r`、DAT 开关），否则与 ATB1 的 4 指标无法并表。
5. **真机锚点只引不造**：gasket-assembly（真机数据 + CAD）、[WireFishing-M](https://pmc.ncbi.nlm.nih.gov/articles/PMC12547867/)（CC-BY-4.0，7 种线缆、触觉+力+多视角，可支撑「柔性件插接确有接触力信号」的论证）、[NIST ATB2/3](https://pmc.ncbi.nlm.nih.gov/articles/PMC9720326/)（线束/皮带真机规则与 MOAD 几何）、Ford / 3M / Fraunhofer 的 weatherstrip 机器人资料（§4，仅作工业可行性引用）。**不要**在任何文档里写「O-ring / grommet / weatherstrip 有公开 benchmark」——检索结果是没有。

---

## 6. 参考链接清单

**评测集 / 任务包 / 数据**
- https://arxiv.org/abs/2408.12593 ；https://berkeleyautomation.github.io/robot-gasket/ ；https://github.com/BerkeleyAutomation/gasket-assembly ；https://github.com/SimeonOA/robot_gasket_assembly
- https://arxiv.org/abs/2606.18097 ；https://chongyuzhu.com/wirecraft/ ；https://github.com/DORLR/WireCraft ；https://github.com/DORLR/WireCraft/blob/main/scripts/wirecraft/demo_ft_sensor.py
- https://github.com/etf-robotics/etf_robotics_aic ；https://www.intrinsic.ai/events/ai-for-industry-challenge
- https://pmc.ncbi.nlm.nih.gov/articles/PMC12547867/ ；https://data.mendeley.com/datasets/64dsrcnhst
- https://arxiv.org/abs/2611.06881 ；https://github.com/BerkeleyAutomation/VABAR
- https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2022.999348/full ；https://pmc.ncbi.nlm.nih.gov/articles/PMC9720326/
- https://www.robot-manipulation.org/nist-moad ；https://github.com/pgavriel/MOADv2
- https://prefrontier.ai/datasets/fitting-gaskets-and-seals-on-assemblies
- https://github.com/nv-jonghwan/NewtonVBD_WeatherStrip
- https://arxiv.org/abs/2606.04206 ；https://github.com/UMass-Embodied-AGI/DLO-Lab ；https://dlo-lab-26.github.io/
- https://arxiv.org/abs/2011.07215 ；https://github.com/Xingyu-Lin/softgym
- https://arxiv.org/abs/2210.13066 ；https://github.com/AdaCompNUS/DaXBench
- https://github.com/GarmentLab/GarmentLab
- https://arxiv.org/abs/2609.10243 ；https://arxiv.org/abs/2611.31577 ；https://arxiv.org/abs/2608.18701 ；https://arxiv.org/abs/2610.26765 ；https://arxiv.org/abs/2605.23847

**求解器 / 接触模型**
- https://mujoco.readthedocs.io/en/4.1.0/XMLreference.html#option-flag-ipc ；https://mujoco.readthedocs.io/en/4.1.0/XMLreference.html#flex-contact-passive ；https://mujoco.readthedocs.io/en/4.1.0/changelog.html ；https://mujoco.readthedocs.io/en/stable/modeling.html#deformable-objects
- https://github.com/google-deepmind/mujoco/releases/tag/4.2.0 ；https://mujoco.readthedocs.io/en/stable/XMLreference.html#flex-contact-ipc
- https://github.com/google-deepmind/mujoco_warp/blob/main/mujoco_warp/_src/ipc.py ；https://mujoco.readthedocs.io/en/latest/_modules/mujoco_warp/_src/ipc.html
- https://ipc-sim.github.io/ ；https://github.com/ipc-sim/IPC ；https://doi.org/10.1145/3386569.3392425
- https://ipctk.xyz/ ；https://github.com/ipc-sim/ipc-toolkit ；https://github.com/ipc-sim/ipc-toolkit/pull/184
- https://ipc-sim.github.io/C-IPC/ ；https://github.com/ipc-sim/Codim-IPC ；https://arxiv.org/abs/2012.04457
- https://ipc-sim.github.io/rigid-ipc/ ；https://github.com/ipc-sim/rigid-ipc
- https://polyfem.github.io/details/contact ；https://github.com/polyfem/polyfem
- https://github.com/spiriMirror/libuipc ；https://spirimirror.github.io/libuipc-doc/
- https://genesis-world.readthedocs.io/en/v1.3.0/user_guide/theory/couplers/ipc_coupler.html ；https://github.com/Genesis-Embodied-AI/genesis-world
- https://simulation-intelligence.github.io/barrier-free/ ；https://arxiv.org/abs/2512.12151 ；https://github.com/wiso-enoji/libuipc/tree/AL-release/apps/AL_examples
- https://newton-physics.github.io/newton/latest/solvers/vbd.html ；https://newton-physics.github.io/newton/latest/api/_generated/newton.solvers.SolverVBD.html ；https://github.com/newton-physics/newton ；https://arxiv.org/abs/2604.15513
- https://arxiv.org/abs/2107.05814 ；https://doi.org/10.1016/j.cma.2022.114820
- https://drake.mit.edu/doxygen_cxx/group__hydroelastic__user__guide.html ；https://drake.mit.edu/doxygen_cxx/group__compliant__contact.html
- https://isaac-sim.github.io/IsaacLab/develop/source/concepts/deformables.html
- https://huggingface.co/api/datasets?search=gasket ；https://huggingface.co/api/datasets?search=o-ring

**真机论文 / 资料（§4）**
- https://research.tue.nl/en/studenttheses/robotic-assembly-of-weatherstrips ；https://assets.w3.tue.nl/w/fileadmin/content/faculteiten/wtb/Onderzoek/Onderzoeksgroepen/Dynamics_and_Control/Master_reports/Bastings_DC_2016.017.pdf
- https://publica.fraunhofer.de/documents/N-77550.html ；https://publica.fraunhofer.de/documents/N-67012.html ；https://publica.fraunhofer.de/handle/publica/315236 ；https://publica.fraunhofer.de/handle/publica/175902
- https://research.tue.nl/nl/publications/6e966008-d0c6-4730-a396-a8111e2a1ec5
- https://www.dbpia.co.kr/journal/articleDetail?nodeId=NODE12940321
- https://www.fromtheroad.ford.com/img/en/articles/2024/how-ford-robot-helpers-ensure-each-ranger-door-is-weatherproof ；https://www.carmag.co.za/news/industry-news/how-man-and-machine-build-the-ford-rangers-doors ；https://www.youtube.com/watch?v=fI7H595ZnIM ；https://auto.jgvogel.cn/c/2020-09-22/1058252.shtml
- https://patents.justia.com/patent/4760636 ；https://patents.justia.com/patent/5201106 ；https://patents.justia.com/patent/8649903 ；https://patents.justia.com/patent/12466247 ；https://patents.google.com/patent/WO2024136234A1/en
- https://link.springer.com/article/10.1186/s40648-017-0088-0 ；https://doi.org/10.1108/aa-12-2016-181 ；https://staff.aist.go.jp/e.yoshida/papers/Ixchel2017_AssemblyAuto.pdf ；https://doi.org/10.1109/humanoids.2014.7041423 ；https://doi.org/10.1016/j.procs.2022.01.236 ；https://re.public.polimi.it/retrieve/handle/11311/1203137/706629/ISM_Monguzzi_et_al_2022.pdf ；https://doi.org/10.1109/icra.2019.8794120 ；https://link.springer.com/article/10.1007/bf02601453
- https://doi.org/10.1016/j.procir.2019.02.027 ；https://doi.org/10.1016/j.rcim.2022.102358 ；https://yiliqin.github.io/assets/paper/ral2023_dual.pdf ；https://doi.org/10.1016/j.rcim.2025.103096 ；https://doi.org/10.9746/sicetr.52.94
