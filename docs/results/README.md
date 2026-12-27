# Saved results (NIST ATB1 v1 proxy, 72-gon hole — NOT NIST CAD)

Files served from docs/results/:

- `b0_proxy.json`, `b0_proxy_interference.json` — B0 kinematic proxy, 4 mm peg, 72-gon hole.
- `panda_solvers_offset010.json`, `panda_solver_sweep.json` — L1 rigid-grasp Franka, PGS/CG/Newton/barrier.
- `panda_l2_sweep.json` — L2 free-peg pick-grasp-insert, soft vs R3 barrier, offsets 0/0.05/0.08/0.10 mm.

Videos: `docs/videos/` (L1 four-way, L1 soft-vs-barrier, L2 soft-vs-barrier, individual L2 clips).

All numbers are CPU runs on this machine; proxy geometry disclaimer applies. L2 grip is marginal (max grasp force ~0.15 N) and the barrier is an R3 explicit-force prototype, not implicit barrier.

- `panda_l2_sweep_force.json` — L2 sweep with force-controlled grip (10 N), offsets 0–0.10 mm.
- `panda_l2_robustness.json` — L2 grasp perturbations (dx ±0.5 mm, dz ±1.5 mm), soft vs barrier.
- `panda_tilt_sweep.json` — L1 1° tilt × compliant holder (4-DOF spring) × soft/barrier sweep, 32 cells (2026-12-26).
