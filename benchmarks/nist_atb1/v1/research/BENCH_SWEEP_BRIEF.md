# 工业装配评测集扫描（brief）

用户：sim2real / 接触力学博士生。当前主线：NIST ATB1（4 mm 销 / 0.104 mm 间隙，ISO 286），
在 MuJoCo 里用软接触 B0，想证明「换接触模型（barrier 硬接触）→ 0.1 mm 间隙里穿透/卡死显著下降」。
已有：L1 刚性夹持 PGS/CG/Newton/barrier 对照；L2 自由抓取插入原型；结果在
`benchmarks/nist_atb1/v1/results/`；仓库 `~/sim2real`，本机 CPU-only（Warp CPU、MuJoCo CPU，无 CUDA 13）。

## 目标
找**其他开源、可复现、有工业装配/接触精度成分**的评测集，用来做「方法先进性」的第二、第三证据；
并对上海 AI Lab 的 **GAUGE**（arXiv 2608.05948，Sage-PhysicalAI/GAUGE，MIT）做批判性评估。

## 评判标准（每个候选逐条给结论）
1. 任务是否含 **小间隙插入 / 接触力**（0.1 mm 级）；还是只有策略成功率 / 视觉；
2. 是否**测接触物理量**（力、穿透、F/T、力-位移曲线），还是只测轨迹/位姿；
3. 仿真后端（MuJoCo / Isaac / SAPIEN / Newton / 自研），**能不能接入我们的 barrier**；
4. 有无**真机/实测数据**（sim2real 证据）还是纯仿真；
5. 许可（MIT/Apache 可商用 vs NVIDIA 非商用/无证）；
6. 活跃度：stars、最近 push、是否已发布代码/数据（不是只有论文）；
7. 本机可行性：CPU-only 能不能跑、数据体积、要不要 GPU/Isaac。
8. 「公认度」：谁在用、是否被论文当 baseline。

## 输出格式
每个候选一行表格：名字 | 链接 | 许可 | 后端 | 任务/间隙 | 是否测力 | 真机数据 | 活跃度(星/最近push) | 接入成本 | 定位(主/辅/不建议)。
最后：Top-3 推荐 + 一条「不建议」理由。每条事实带 URL。

## 已知候选（需核实，别只抄）
- NIST ATB1 / Factory / IndustReal / ManipulationNet ATB M1（已用）
- GAUGE（上海 AI Lab，物理保真度，22 任务族 / 14 引擎任务；Sage-PhysicalAI/GAUGE）
- ManiSkill3 PegInsertionSide-v1
- AssembleBench (hud-evals/assemble-bench) — 14 tabletop tasks 模仿 NIST ATB1
- LABIT-simulation (IRP-HKA) — MuJoCo insertion benchmark
- FINEST (Awilekong) — peg-in-hole / connectors / gear
- REASSEMBLE (TUWIEN-ASL) — 多模态装配数据集
- CRISP（arXiv 2609.21761）
- QBIT（arXiv 2503.07479）
- 自找其他：如 RoboTwin?/AssemblyBench?/IndustReal follow-ups/BEHAVIOR?/FMB?/TaCo? 等（只列真正相关的）
