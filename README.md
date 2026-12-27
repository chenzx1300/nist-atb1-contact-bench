# NIST ATB1 contact-model benchmark (MuJoCo / Newton)

**What this is** — a small, reproducible benchmark that measures whether *contact model* (soft penalty vs. barrier/hard contact) or *solver* (PGS / CG / Newton) is what limits simulation fidelity for tight-clearance robotic assembly. Task: NIST Assembly Task Board 1 — a 4 mm steel peg into a hole with **0.104 mm diametral clearance**, driven by a Franka Panda. Includes a rigid-grasp tier (L1), a free-pick-grasp-insert tier (L2), a 1° tilt + compliant-holder sweep, and a set of survey/probe notes on deformable-assembly benchmarks (seal installation), Newton's VBD contact laws, and related literature (IPC/barrier, NeDO, Motphys, 51WORLD).

**TL;DR (measured on CPU, MuJoCo 4.1, 72-gon proxy hole)**

| condition | soft contact (PGS/CG/Newton) | our barrier prototype (R3) |
|---|---|---|
| 0° tilt, 0.10 mm offset | penetration **31.7–31.8 µm** for all three solvers; jams at 2.07–2.17 mm depth | **0 µm**, inserts full 2.95 mm, peak force 3.16 N (vs 17.7 N) |
| 1° tilt, 0.05–0.10 mm offset | fails from 0.05 mm (2.04 mm) | passes all 4 offsets (2.94–2.95 mm) |
| compliant holder (4-DOF spring) | passes all, 22–41 µm penetration | **unstable (explicit force)** — needs an implicit barrier |
| L2 free grasp, 0.10 mm offset | fails | passes (4.58 mm) |
| L2 grasp perturbations (5 cases) | 1/5 pass | 5/5 pass |

Conclusion: **swapping solvers does not change penetration; swapping the contact model does.** The R3 prototype is an explicit external force (not an implicit barrier) and diverges with a compliant holder — the next step is an implicit barrier (Newton VBD / ADMM coupling).

## Reports (open in a browser; static HTML, no build step)

Serve `docs/` locally: `python3 -m http.server 8765 --directory docs`, then:

| page | content |
|---|---|
| `docs/paper_rigid_report.html` | **paper-style report** (background, survey, method, evaluation, results, discussion + videos) |
| `docs/flexible_industry_report.html` | deformable assembly: NeDO / CMAME barrier, Motphys (谋先飞), 51WORLD; where we can contribute |
| `docs/flexible_body_report.html` | deformable benchmarks + Newton/MuJoCo probes (tested numbers) |
| `docs/benchmark_options.html` | rigid-assembly benchmark survey (FINEST, QBIT, GAUGE, ManiSkill3, …) |
| `docs/g0_ab_report.html`, `docs/g0_next_step.html` | G0 checklist and progress |
| `docs/evaluation_plan.html` | evaluation protocol (gates G0–G3, metrics, budget) |
| `docs/newton_solvers_explained.html` | from-first-principles explainer of Newton / MuJoCo solvers (see also `docs/newton_solvers_readme.md`) |

## Repository layout

```
benchmarks/nist_atb1/v1/
  spec.yaml                 benchmark spec (draft)
  README.md                 full results tables + notes (read this for details)
  sim/panda_insert.py       L1: rigid grasp, --tilt, --compliant, --contact soft|barrier
  sim/panda_l2.py           L2: free peg, force-controlled grip, grasp perturbations
  sim/run_sweep.py          L1 solver sweep  -> results/panda_solver_sweep.json
  sim/run_tilt_sweep.py     L1 32-cell tilt x compliance sweep -> results/panda_tilt_sweep.json
  sim/run_l2_sweep_force.py L2 offset sweep    -> results/panda_l2_sweep_force.json
  sim/run_l2_robust.py      L2 grasp perturbations -> results/panda_l2_robustness.json
  sim/run_l2_render.py, render_all.py  render videos
  sim/peg_hole_proxy.py     standalone 72-gon proxy scene
  sim/newton_soft_rigid_probe.py   headless Newton VBD soft-rigid probe (CPU)
  sim/newton_barrier_law_check.py  evaluates Newton's rigid-soft contact law
  sim/mj_flex/              MuJoCo official RJ45 flex model (Apache-2.0), CPU runnable
  results/*.json            all numbers
  videos/*.mp4              videos (Franka, soft vs barrier, L1/L2)
  research/                 surveys & probes (benchmarks, Newton, R1/R2 spike, related work)
docs/                       HTML reports + figures + videos (+ KaTeX)
experiments/                earlier Newton/MuJoCo solver experiments (LCP, XPBD, box stack)
assets/mujoco_menagerie/franka_emika_panda/   Franka model (Apache-2.0, mujoco_menagerie)
newton/                     NOT vendored here: clone newton-physics/newton @ 26f4fbc (v1.10.0.dev0)
```

## Quickstart

```bash
python3.11+ -m venv .venv && . .venv/bin/activate
pip install mujoco numpy pillow            # MuJoCo >= 4.1
# optional, for the Newton probes:
git clone https://github.com/newton-physics/newton.git && git -C newton checkout 26f4fbc
pip install -e "./newton[sim]" warp-lang usd-core

# L1 single run — 0.10 mm offset, soft contact vs barrier
python benchmarks/nist_atb1/v1/sim/panda_insert.py --solver pgs --contact soft    --offset 0.10
python benchmarks/nist_atb1/v1/sim/panda_insert.py --solver pgs --contact barrier --offset 0.10
# with tilt / compliant holder
python benchmarks/nist_atb1/v1/sim/panda_insert.py --contact barrier --offset 0.10 --tilt 1.0 --compliant

# sweeps (write JSON into results/)
python benchmarks/nist_atb1/v1/sim/run_sweep.py
python benchmarks/nist_atb1/v1/sim/run_tilt_sweep.py
python benchmarks/nist_atb1/v1/sim/run_l2_sweep_force.py
```

MuJoCo rendering needs `MUJOCO_GL=egl` (already set in the scripts). The 72-gon hole is a **proxy** — replacing it with the NIST ATB1 CAD is an open G0 item (see `benchmarks/nist_atb1/v1/spec.yaml`, `docs/g0_next_step.html`).

## Earlier Newton solver study (in `experiments/` + `docs/newton_solvers_explained.html`)

| experiment | result |
|---|---|
| 2-contact LCP | PGS contraction ratio 0.9048 (= (39/41)²), 1e-5 in 60 iterations; Newton active set exact in 1 step |
| MuJoCo 4-box stack | Newton 0.7 it/step, CG 1.6–2.6, PGS 44 (cap 100); converged penetration 0.48 mm for all |
| XPBD chain | for fixed k, strain converges to an iteration-independent plateau (k=1e4 → 7.85 %); α=0 PBD drifts |

## Known limitations / things not to over-claim

- The hole is a 72-gon proxy, not NIST CAD; L2 grasp force is ~2.6 N (10 N commanded) and slips 3–5 mm → **prototype, not grasp-robustness evidence**.
- The R3 barrier is an **explicit external force** (`xfrc_applied`), not an implicit barrier; it diverges with the compliant holder (tested dt 0.5 / 0.1 / 0.05 ms).
- Soft-contact jam depth at 0.08–0.10 mm is settle-sensitive (1.43→2.05 mm when the pre-roll changed 0.2 s→0.4 s); penetration and forces are stable to ~1–3 %. Treat jam depths as scatter.
- "Barrier" in Newton's VBD is a log-tail penalty that only departs from the quadratic law once penetration > particle_radius/2 (evaluated with Newton's own law; see `research/FLEX_PROBE_NEWTON.md`).

## Third-party

- **MuJoCo** (Apache-2.0) — engine + `model/flex/rj45.xml` + assets (Apache-2.0, DeepMind).
- **mujoco_menagerie** Franka Panda (Apache-2.0) — included for reproducibility.
- **Newton** (Apache-2.0, NVIDIA) — not vendored; pinned commit `26f4fbc` (v1.10.0.dev0).
- NIST ATB1 CAD (STL) — **not included**; mirror: https://github.com/ManipulationNet/mnet_client (license not stated there).
- Literature references are cited in the reports; no third-party code is copied except where noted.

## License

Code: Apache-2.0 (see `LICENSE`). Reports/docs: CC BY 4.0. Third-party assets keep their own licenses (see `THIRD_PARTY.md`).

## Roadmap

1. Replace proxy hole with NIST ATB1 CAD; add 8 mm and D-sub cases; freeze `spec.yaml` (SHA-256).
2. Replace R3 with an implicit barrier (Newton VBD or MuJoCo+VBD ADMM coupling).
3. Deformable seal task package (`soft_seal_insert`): MuJoCo flex + 2D IPC flag, Newton VBD log-barrier with small particle radius.
4. Second evidence on external benchmarks: FINEST (0.01–2 mm clearance, wrench), QBIT metrics.
