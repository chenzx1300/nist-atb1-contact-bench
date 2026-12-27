# R1 / R2 技术 spike：现状勘查（2026-12-26）

范围：回答 G0 第 4 项「运行时路线选 R1（Newton 原生 + barrier）还是 R2（ADMM 耦合）」，先用源码勘查把「改参数 vs 写算法」分清楚。

## 结论（先看这个）

| 问题 | 答案 | 证据 |
|---|---|---|
| Newton VBD 有刚体–刚体 barrier 吗？ | **没有**。刚体–刚体只有软接触（quadratic），唯一 barrier 开关是刚体–粒子接触的 `rigid_soft_contact_use_log_barrier`（默认 False） | `newton/_src/solvers/vbd/solver_vbd.py:492` |
| 刚体–刚体接触有什么可选？ | 软接触 + 摩擦 + `rigid_contact_history`（数值 warm start） | `solver_vbd.py:489` |
| 有现成的多求解器耦合框架吗？ | **有**：`SolverCoupled` / `SolverCoupledADMM` / `SolverCoupledProxy`（experimental），已有 MuJoCo+VBD 例子 | `newton/_src/solvers/coupled/`；`examples/multiphysics/example_mujoco_vbd_admm_solver.py`、`example_mujoco_franka_vbd_cable_admm_solver.py` |
| 有现成的接触类例子可用吗？ | 有：`examples/contacts/example_contacts_rj45_plug.py`（RJ45 插入，SolverVBD）、`examples/vbd/example_vbd_rigid_rigid_contact.py`、`examples/contacts/example_nut_bolt_sdf.py` | 源码 |
| 碰撞几何支持真 CAD 吗？ | 支持 mesh–mesh / mesh SDF 接触（`geometry/sdf_contact.py`、`create_narrow_phase_process_mesh_mesh_contacts_kernel`），不再只能凸包 | `geometry/sdf_contact.py` |

**判定**：
- **R1 = 写算法**：要在 VBD 的刚体接触里加一个 log barrier（接触流形 → 势能 → Hessian → 线搜索里的 barrier 项），不是调 kwarg。
- **R2 = 接框架 + 还缺硬接触来源**：ADMM 耦合有现成例子；但 ADMM 只是把两个求解器的力耦合起来，VBD 那一侧仍然是软接触 —— 除非把 part/fixture 用 VBD 粒子（triangle mesh）表示，走粒子自接触的 log barrier。
- **R3（现有显式力外挂）= fallback / 对照**，不能进主结论。

## 下一步 spike（最小可判定实验）

1. **R2 最小验证（优先，1–2 天）**：把 `example_mujoco_vbd_admm_solver.py` 改成 Franka（MuJoCo）+ 4 mm 销（VBD 粒子网格）+ 72 边孔壁，跑 0.10 mm 偏移，看是否能插到底、穿透多大、单步多慢（CPU 上 Warp）。
2. **R1 最小验证（1–2 天）**：在 `example_vbd_rigid_rigid_contact.py` 里读 VBD 的刚体接触代码，估计把 log barrier 加进去要改哪几个 kernel（`rigid_vbd_kernels.py` 的 contact 部分），写一张改动清单 + 工时估计。
3. 判决：能跑通且单步 ≤ 2× MuJoCo → 定 R1/R2；否则退回 R3 并调整论文定位。

## 风险
- 本机 CPU-only（Warp CPU 可跑，CUDA 13 驱动缺失）；VBD 在 CPU 上步时可能比 MuJoCo 慢一个量级，要量。
- Newton v1.10 的 coupled 模块标 experimental，API 可能改。
- VBD 的粒子 barrier 用的是 soft-body 语义，刚体孔壁的三角网格精度（0.1 mm 间隙）需要实测。
