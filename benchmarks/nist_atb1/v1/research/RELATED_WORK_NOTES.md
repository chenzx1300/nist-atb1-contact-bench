# 相关前沿与产业界笔记（2026-12-26）

## 学术
- **NeDO（Neural Deformable Optimizer）** — arXiv 2612.31513（2026-12）；作者 Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen（大连理工大学 + NVIDIA）；代码 https://github.com/zhojyu/nedo （简化推理 + 检查点 + 2026-12-08 训练代码）；项目页 https://zhoujingyu.com/nedo/ 。
  - 方法：隐式 Euler 增量势能求解，GNN（约 113,574 参数）在网格邻接上预测一步更新；接触由数值模块 + DAT（divide & truncate）截断；自监督 15 件单层服装 + 56 段人体动作，RTX 4090 48m47s。
  - 集成：https://github.com/newton-physics/newton-neural PR #8（SolverNeDO，向刚体/关节扩展）。
  - 测过环境：CUDA 12 Linux GPU（我们这台机无 GPU 13 驱动 → 未跑）。
- **CMAME barrier 代表**：Zhao, Choo, Jiang, Jiang, Soga, "A barrier method for frictional contact on embedded interfaces", CMAME 393 (2022) 114820, DOI 10.1016/j.cma.2022.114820（作者报告稳健且成本与罚函数相当）。
- CMAME 2024–25 还有 mortar 摩擦接触、interface-stabilized contact、penalty 方法对比等；核心论点：软约束允许穿透，barrier 可压到 0，代价是 Newton 迭代/线搜索。

## 产业界
- **谋先飞 Motphys**（北京）：自研 MotrixSim 引擎（2026-11 发 1.0）、MotrixStudio / MotrixLab / MotrixGen / MotrixBench；官网 https://www.motphys.com/zh/motrixsim/ 。
  - 支持 MJCF 原生导入、柔性体仿真、CPU/GPU 并行；PyPI `motrixsim` 1.0.0（Apache-2.0，要求 Python >=3.10,<3.14）；GitHub Motphys/motrixsim 191★；社区版免费仅学术/不可商用（官网写「COMMUNITY 免费，仅限学术研究与学习」）。
  - 本机：sim2real venv 是 Python 3.14，系统 3.10 无 pip/ensurepip → 本轮未安装成功，待建 3.10 环境测试。
  - 未见公开的接触精度 benchmark/装配任务包（公开宣传 G1 动作跟踪训练效率）。
- **51WORLD（五一视界）**：AperOne（2026-08）具身智能应用闭环平台：Testing 选型评测 / Training / Operations；AperData、AES、AperLab（2026-12，动捕真值+实机复现）；场景偏巡检、矿井、农业、数字工厂、低空。未查到具身仿真/接触算法开源；评测是场景级整机横向对比，不涉及接触力学保真度。
- 开源柔性体装配基准为空（见 `SOFT_BENCH_SWEEP.md`）：WireCraft（CoRL 2026，Isaac GPU-only）、gasket-assembly（CASE 2024 真机垫圈压装，无仿真）、MuJoCo `model/flex/rj45.xml`（本机 0.1–0.2 ms/步）。
