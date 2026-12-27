# 柔性体（密封条/线束）：Newton 与现有方法的实测探针（2026-12-26）

目的：在「车门密封胶条」这类柔性体装配上，现有做法（MuJoCo 里 R3 显式 barrier）和 Newton 自带方式是否可用？
本机：CPU-only，`.venv` 里是 newton v1.10.0.dev0 + warp 1.20（新增装了 `usd-core 26.11` 以便跑 Newton 自带例子）。

## 1. Newton 在 CPU 上能跑（已实测）

| 例子 | 命令 | 结果 |
|---|---|---|
| 软体悬挂 | `.venv/bin/python -m newton.examples softbody_hanging --viewer null --test --num-frames 10 --device cpu` | 跑通（约 1 分钟编译内核后出结果） |
| 柔性布 vs 6 种刚体 | `benchmarks/nist_atb1/v1/sim/newton_soft_rigid_probe.py --frames 60 [--log-barrier]` | 60 帧 72–80 s（≈1.2 s/帧 CPU）；473–549 个软接触；6 个刚体落在布兜里稳定 |

（例子里 `import pxr` 需要 USD，已 `pip install usd-core` 解决；`--viewer null` 无显示器可行。）

## 2. 关键否定结果：Newton 的「刚体–柔性 log barrier」在 µm 尺度上根本不启用

`newton/_src/solvers/vbd/rigid_vbd_kernels.py:2102` `_evaluate_rigid_soft_contact_force_norm`：

- 粒子半径 r>0 且距离 d ∈ (d_min, τ=r/2) 时走 log barrier：力 = k·τ²/d；
- **d ≥ τ（即穿透 < r/2）时退回二次罚函数**：力 = k·(r − d)。

用 Newton 自己的函数实算（`sim/newton_barrier_law_check.py`，k=1e5）：

| 粒子半径 r | τ = r/2 | barrier 与二次罚函数开始不同的穿透深度 |
|---|---|---|
| 3 mm（Newton 例子里布的默认值） | 1.5 mm | **> 1.5 mm**（1–1400 µm 完全一样） |
| 200 µm | 100 µm | > 100 µm（200 µm 时 200 N vs 二次 20 N，10 倍） |
| 50 µm | 25 µm | > 25 µm（50 µm 时 12.5 N vs 5 N） |

并且实测：`example_vbd_soft_rigid_contact` 60 帧，`rigid_soft_contact_use_log_barrier=True/False` 的
刚体终点高度**逐位相同**（6 个刚体 z 到 16 位小数一致）——因为这个例子里穿透 < r/2，barrier 分支没被触发。

**含义**：Newton 的「barrier」是一个**带对数尾的罚函数**，激活阈值绑在粒子半径上（τ=r/2），不是 IPC 那种
以 d̂ 为参数的独立 barrier；在 0.1 mm 间隙的装配问题上，默认半径（mm 级）下它 = 普通软接触。
想让它起作用，必须把粒子半径压到 ≤ 2×目标穿透（例如 r=0.2 mm → τ=0.1 mm；r=50 µm → τ=25 µm）——
这同时改了几何接触厚度、刚度和稳定性，不是一个开关，是一次设计改动。

## 3. 现有方法（我们自己的 R3 显式 barrier）对柔性体不能直接用

- `panda_insert.barrier_force` 的几何是「销轴线段 vs 72 个孔壁 box」，针对刚体销；密封条是
  可变形体 vs 刚性槽的**面接触**，没有对应实现（R3 在柔顺夹持下已经发散，见 README 的 G0 段）。
- MuJoCo 侧没有可用于 R3 的可变形体接触流形（flexcomp 是软体但不是我们的封闭形式），
  要把 barrier 装到柔性体上等于换架构。
- 结论：柔性体上「barrier 硬接触」的载体只能是 Newton VBD（粒子/四面体 + log barrier），
  而不是现有 MuJoCo 脚本。

## 4. 如果要做「密封条装配」：方向建议（按可行性）

1. **调半径方向（最快，1 周内可出对比）**：在 Newton VBD 上做一个「密封条压入 U 形槽」最小场景：
   软的四面体/网格条 + 刚性槽（mesh），先按 Newton 默认 law 跑（等价软接触 B0），
   再把粒子半径设到 ≤ 2×目标穿透（如 0.1 mm 间隙 → 条厚 0.2 mm，r=0.1 mm），开 `rigid_soft_contact_use_log_barrier`
   跑 B1；指标同 ATB1：穿透、压入力峰值、是否卡住、CPU 步时。**证据级别**：作为「barrier 在柔性体上是否可迁移」的第一组数。
2. **改 law 方向（更干净，但要写内核）**：把 VBD 的刚体–柔性接触 law 改成 IPC 式独立 d̂ 的 log barrier：
   `b(d) = -κ (d̂−d)² ln(d/d̂)`（d<d̂），激活只由 d̂ 决定、与粒子半径解耦；在 `rigid_vbd_kernels.py` 里替换
   `_evaluate_rigid_soft_contact_force_norm` 并加一个 `barrier_dhat` 参数。这直接对应我们论文的 claim，
   也是 Newton 上游可以提 PR 的点。
3. **耦合方向（工程最重）**：MuJoCo 机器人 + Newton VBD 密封条，走 `SolverCoupledADMM`（已有 MuJoCo+VBD 例子），
   把机器人驱动留在 MuJoCo、把柔性体接触交给 VBD。适合「策略/机器人端在 MuJoCo 里训」的情形。
4. 不建议：把现有 explicit-force R3 往柔性体上硬套（柔顺夹持已经证明它不稳）。

## 运行产物
- `sim/newton_soft_rigid_probe.py` — CPU 无头跑 Newton VBD 软-刚接触例子，带 barrier 开关与 gap 统计
- `sim/newton_barrier_law_check.py` — 直接调用 Newton 自己的接触 law 做数值对照
- `results/` 暂无新增 JSON（探针输出在 stdout；如需留档：`--out results/xxx.json`）
