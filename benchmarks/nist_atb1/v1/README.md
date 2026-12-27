# NIST ATB1 benchmark · v1

Status: **draft** (not frozen). Freeze at G0 after the geometry/runtime spike.

## What is frozen here

- Parts and ISO 286 clearance bands from Factory (RSS 2022) Table III.
- Five cases: 4 mm peg, 8 mm peg, D-sub, gear-on-shaft, M8 nut.
- Official (IndustReal) and strict success criteria; jam definition.
- Two-layer metric set (solver / task), baselines B0–B3, sampling and CI.
- Runtime paths R1–R4 to be decided at G0.

`spec.yaml` is the single source of truth. Do not edit after `status: frozen`;
append amendments under `amendments:` instead.

## Layout

```
v1/
  spec.yaml                 # frozen spec (draft until G0)
  sim/peg_hole_proxy.py     # 4 mm peg + 72-gon hole, MuJoCo, B0 baseline
  results/                  # JSON outputs (append-only)
```

## Run the proxy

```bash
cd sim2real-repo
.venv/bin/python benchmarks/nist_atb1/v1/sim/peg_hole_proxy.py \
  --offsets 0,0.02,0.05,0.06,0.08,0.10 --speeds 5
```

Outputs `results/b0_proxy.json`.

## What the proxy is — and is not

- It is a **4 mm peg + 72-gon hole** whose flat inradius is 2.052 mm, so the
  flat-to-peg diametral clearance is 0.104 mm.
- It is **not** the NIST part: no chamfer, no tilt, no robot arm, no F/T. It is a
  geometry/runtime spike to see whether MuJoCo can even represent the clearance.
- The peg is a 1 g steel cylinder on three slide joints driven by stiff position
  servos; walls are static boxes with MuJoCo's default soft contact
  (`solref="0.02 1"`, `solimp="0.9 0.95 0.001"`).

## First B0 result (2026-12-13)

dt = 0.1 ms, insertion speed 5 mm/s, depth target 3 mm.

| lateral offset | max penetration | max contact force | strict success | jam |
|---:|---:|---:|:---:|:---:|
| 0.00 mm | 0 µm | 0 N | yes | no |
| 0.02 mm | 0 µm | 0 N | yes | no |
| 0.05 mm | 24.7 µm | 0.008 N | yes | no |
| 0.06 mm | 33.9 µm | 0.016 N | yes | no |
| 0.08 mm | 52.5 µm | 0.047 N | yes | no |
| 0.10 mm | 71.1 µm | 0.143 N | yes | no |

Read this table carefully:

1. **The clearance is real**: offsets 0 and 0.02 mm produce zero contacts and
   zero penetration; the peg passes without touching.
2. **Soft contact squeezes through**: at 0.10 mm offset the nominal interference
   is 48 µm, yet the peg still reaches 3 mm depth with **71 µm penetration**.
   The 50 µm target is already violated in the easiest possible geometry.
3. **Force is tiny**: max 0.14 N because the peg is 1 g and the servo is stiff.
   This is not an industrial force level; the proxy cannot yet test jam at 5 N.
4. **MuJoCo can represent the geometry**, but only with a 72-gon approximation;
   flat facets and soft contacts dominate at this scale. That is why the barrier
   path (triangle mesh, no soft-constraint ceiling) is the candidate.

## Video pipeline proof

`videos/proxy_b0_offset010.mp4` — 3 s, 640×360, EGL offscreen render of the
proxy at 0.10 mm offset, with burned-in penetration/force overlay (71 µm,
0.143 N). It proves the render → overlay → ffmpeg chain works on this CPU-only
box. It is **not** a Franka/NIST clip and **not** a solver comparison; the
final video track is specified in the evaluation plan §5.5.

## Franka + 4 mm peg: MuJoCo solver comparison (P1, 2026-12-14)

Scene: `sim/scene_panda_peg.xml` (Franka Panda, 4 mm peg at fingertip height,
72-gon hole, 0.104 mm clearance), scripted IK insertion at 5 mm/s, dt = 0.5 ms.
Robot-link contacts are disabled; only peg-vs-wall contacts are active (or the
barrier force in V3).

| offset | solver | final depth | max penetration | max force | strict |
|---:|---|---:|---:|---:|:---:|
| 0.05 | PGS | 2.94 mm | 0 µm | 0 N | yes |
| 0.05 | CG | 2.94 mm | 0 µm | 0 N | yes |
| 0.05 | Newton | 2.94 mm | 0 µm | 0 N | yes |
| 0.05 | V3 barrier (R3) | 2.95 mm | 0 µm | 0.9 N | yes |
| 0.08 | PGS | 1.43 mm | 26.5 µm | 18.2 N | no |
| 0.08 | CG | 2.43 mm | 26.5 µm | 15.3 N | no |
| 0.08 | Newton | 2.40 mm | 26.5 µm | 16.3 N | no |
| 0.08 | V3 barrier (R3) | 2.95 mm | 0 µm | 2.1 N | yes |
| 0.10 | PGS | 1.48 mm | 32.8 µm | 18.1 N | no |
| 0.10 | CG | 1.99 mm | 33.0 µm | 18.0 N | no |
| 0.10 | Newton | 1.89 mm | 32.8 µm | 19.3 N | no |
| 0.10 | V3 barrier (R3) | 2.95 mm | 0 µm | 3.2 N | yes |

What this says:

1. **Changing the solver does not change static penetration.** At 0.08 and 0.10 mm
   the max penetration is identical across PGS/CG/Newton (26.5 / 32.8 µm) — it is
   set by the soft-contact law, not by how well the complementarity problem is
   solved. Only a different contact model (barrier) can move this number.
2. **Solvers do differ dynamically.** At 0.08 mm PGS jams at 1.43 mm while CG/Newton
   reach 2.4 mm; at 0.10 mm the range is 1.48–1.99 mm, with 15–19 N peaks.
3. **The barrier prototype removes both jam and penetration.** It inserts to 2.95 mm
   with 0 µm penetration and ≤3.2 N total force: the lateral barrier force centres
   the peg before it wedges. At 0.05 mm the soft contact is contact-free and all
   models pass.
4. **Grasp was missing — and the geometry was wrong.** The peg used to be attached at
   hand-local z = 0.058 (palm side), while the fingertip pads sit at z ≈ 0.103, so the
   fingers closed 45 mm below the peg. It is now attached at fingertip height and the
   fingers close around it. The joint is still rigid (a weld, not a grasp). A free-peg
   test at fingertip height gives 4 finger contacts at 0.15 mm penetration, so the stock
   fingers can grip a 4 mm peg; a pick-grasp-insert tier is the next step (see below).

V3 is **not** the implicit barrier of VBD: it is the R3 fallback, an explicit barrier
potential evaluated on the peg-vs-wall boxes and applied through `xfrc_applied`
(kappa = 20, dhat = 0.2 mm, force cap 300 N, dt = 0.5 ms). It must be re-run with the
implicit barrier (R1/R2) and the real NIST CAD before it counts as final.

The NIST ATB1 STL zip is in `assets/nist_atb1/` (4 mm peg is 4×4×50 mm; board is
384×384×9 mm). The simulation still uses the 72-gon hole; swapping in the real
board hole and a trimmed peg is the next geometry step.

Videos: `videos/panda_soft_vs_barrier_offset010.mp4` (V0 soft | V3 barrier),
`videos/panda_solvers_offset010.mp4` (PGS | CG | Newton). Force/depth plot:
`docs/figures/panda_solvers.png`.

## L2 pick-grasp-insert prototype (2026-12-14)

`sim/panda_l2.py` (scene `sim/scene_panda_l2.xml`): the peg is a **free body**
standing in a 72-gon tray at x = 0.6345; the insert hole is at x = 0.5545. The
script approaches, descends, closes the fingers, lifts, transports, and inserts
at a chosen lateral offset. Peg–finger friction is 0.8; arm links do not collide;
only fingers, peg, tray and insert plate are in the contact set.

First result at 0.10 mm offset (one seed, dt = 0.5 ms):

| contact | grasp | slip_final | insert depth | strict |
|---|---|---:|---:|:---:|
| soft | yes | 0.7 mm | 0.0 mm (peg rests on plate top) | no |
| barrier (R3) | yes | 3.8 mm | 4.6 mm | yes |

Full L2 sweep (`results/panda_l2_sweep.json`; insert depth in mm):

| offset (mm) | soft | barrier |
|---:|---|---|
| 0.00 | 4.57 (pass) | 4.57 (pass) |
| 0.05 | 4.57 (pass) | 4.57 (pass) |
| 0.08 | 4.58 (pass) | 4.57 (pass) |
| 0.10 | 0.00 (peg on plate top, fail) | 4.57 (pass) |

Hole-wall penetration at 0.10 mm: soft 44.9 um, barrier 0.0 um (the R3 prototype
still has 112-165 um on the tray/stand contacts, which are reported separately as
`max_other_pen_um`). Transport slip is 4.5 mm for both; insertion-phase slip is
8.3 mm (soft) vs 9.6 mm (barrier) in the relative hand-peg vector, i.e. the peg
also slips inside the fingers during insertion.
The L2 prototype proves the pick/lift/transport
path works and that the barrier can change the task outcome even through a grasp.
But the grip is **marginal**: the tendon actuator only closes to a position (max grasp
force ≈0.15 N), and transient slip reaches 4.5 mm in transport (8–10 mm peak during
insertion). That is a property
of this simplified gripper model, not a validated grasp; treat L2 as a prototype, not
as evidence about grasp robustness.

L2 does not replace L1: L1 (rigid grasp) is the controlled contact-model comparison;
L2 adds grasp, slip and pick, and must be reported separately.

L2 soft-vs-barrier video (0.10 mm offset): `videos/panda_l2_soft_vs_barrier_offset010.mp4`
(left soft, right barrier; 10 fps prototype clip). At t = 6.5 s the soft peg sits on
the plate (z = 506.5 mm) while the barrier peg is entering (z = 504.3 mm).

### Force-controlled grip and L2 perturbation check (2026-12-14)

The finger tendon actuator is now driven in **force mode** (`gain=1`, `bias=0`,
ctrl = N; negative closes). At 10 N command the measured peg–finger normal force is
2.6 N, and transport slip drops from 4.5 mm to 3.3 mm (`results/panda_l2_sweep_force.json`).
Insertion outcome is unchanged: at 0.10 mm offset soft still fails (peg on plate),
barrier inserts 4.58 mm; 0/0.05/0.08 mm both pass.

Grasp perturbation check at 0.10 mm offset (dx,dz relative to nominal grasp; 5
conditions x 2 contacts, force grip 10 N, `results/panda_l2_robustness.json`):

| condition | soft insertion | barrier insertion |
|---|---:|---:|
| dx = -0.5 mm | fail | pass |
| dx = +0.5 mm | pass | pass |
| dz = -1.5 mm | fail | pass |
| dz = 0 | fail | pass |
| dz = +1.5 mm | fail | pass |

Grasp itself succeeded 10/10; insertion success is soft 1/5 and barrier 5/5.
The soft pass at dx=+0.5 mm is a single-seed asymmetry, not a trend. Tray/stand
penetration rises to ~0.5 mm under the 10 N squeeze (reported as `max_other_pen_um`);
hole-wall penetration stays 30 um (soft) / 0 (barrier).

## G0 item 1: 1° tilt + compliant holder (2026-12-26)

`sim/panda_insert.py` now takes `--tilt DEG` and `--compliant` (a 4-DOF spring
holder on the peg: slides x/y k = 200 N/m, hinges rx/ry k = 20 N·m/rad, ζ ≈ 0.3,
armature 5 g / 1e-4 kg·m² for numerical stability). The IK now drives the peg
**tip** to the target, not the hand, so a tilt does not silently shift the tip
away from the hole axis. Sweep: `sim/run_tilt_sweep.py` →
`results/panda_tilt_sweep.json` (32 cells: tilt ∈ {0°,1°} × compliant ∈ {off,on}
× contact ∈ {soft,barrier} × offset ∈ {0, 0.05, 0.08, 0.10} mm; PGS, 5 mm/s,
dt = 0.5 ms; the 4 rigid-grasp cells reproduce the earlier table exactly).

Final insertion depth in mm (✓ = strict success, depth ≥ 2.5 mm):

| tilt | holder | contact | 0.00 | 0.05 | 0.08 | 0.10 |
|---:|---|---|---:|---:|---:|---:|
| 0° | rigid | soft | 2.94 ✓ | 2.94 ✓ | 2.05 ✗ (26.2 µm) | 2.17 ✗ (31.7 µm) |
| 0° | rigid | barrier | 2.94 ✓ | 2.94 ✓ | 2.95 ✓ | 2.95 ✓ |
| 0° | compliant | soft | 2.94 ✓ | 2.94 ✓ | 2.93 ✓ | 2.93 ✓ |
| 0° | compliant | barrier | unstable | 2.62 (unstable) | unstable | unstable |
| 1° | rigid | soft | 2.94 ✓ | 2.04 ✗ | 2.04 ✗ | 0.00 ✗ (jam) |
| 1° | rigid | barrier | 2.94 ✓ | 2.94 ✓ | 2.95 ✓ | 2.95 ✓ |
| 1° | compliant | soft | 2.94 ✓ | 2.93 ✓ | 2.93 ✓ | 2.93 ✓ |
| 1° | compliant | barrier | unstable | unstable | unstable | unstable |

Canonical rerun 2026-12-26 (current code: settle 0.4 s of sim time, tip-target IK):
`panda_solver_sweep.json` and `panda_tilt_sweep.json` were regenerated with the
current `panda_insert.py`. Penetration and peak force are stable to ~1–3 %
(0.10 mm: 31.7 µm / 17.7 N vs 32.7 µm / 18.1 N before), but the jammed final
depth of the soft cases is settle-sensitive (0.08 mm: 1.43 → 2.05 mm; 0.10 mm:
1.48 → 2.17 mm; for PGS). Treat depths at 0.08/0.10 mm as run-to-run scatter of
the jam state, not as a precise value. The barrier cells and all pass/fail
verdicts are unchanged. `panda_l2_sweep_force.json` was re-run unchanged
(`panda_l2.py` settle is fixed at 600 steps, unaffected by the change).

What this says:

1. **A 1° tilt breaks the rigid-grasp soft baseline even at 0.05 mm** (2.04 mm,
   11 N) while the barrier still inserts to 2.95 mm with 0 µm penetration and
   ≤ 4.2 N — the wedge force of the barrier straightens the peg. This is a
   stronger demonstration than the untilted 0.10 mm case.
2. **The compliant holder makes the soft baseline pass everything** (2.93–2.94 mm
   at 1° × 0.10 mm), at the price of 24–50 µm of soft-contact penetration and
   under 0.32 N. The holder recentres the peg passively, so compliance and the
   barrier are partly redundant — they must be reported as two different fixes,
   not stacked into one claim.
3. **R3 (explicit barrier force) does not survive a compliant holder.** All 8
   compliant+barrier cells explode (penetration 1.4–2.0 mm, 1.6–3.0 kN forces,
   hinge range hit). The barrier stiffness is O(1e5) N/m against a 200 N/m
   spring on a ~1 g peg, so explicit forward-Euler integration diverges. With
   proper 0.4 s settling it still diverges at dt = 0.1 ms and dt = 0.05 ms
   (checked at 0.10 mm offset: 2026 N / 2142 N peak, 2 mm penetration). This is
   the strongest argument so far that R3 is a stopgap and R1/R2 needs a real
   implicit barrier — see `research/B_SPIKE_R1_R2.md`.



## Next steps (G0)

- [x] Add 1° tilt and a compliant holder; re-run offsets 0–0.1 mm (done 2026-12-26; see section above)
- [ ] Replace the 72-gon with the actual NIST 4 mm peg/hole CAD; check facet error.
- [ ] Add the 8 mm and D-sub cases.
- [ ] Decide runtime path R1 (Newton native + barrier) vs R2 (ADMM + barrier part). Source survey done 2026-12-26: see `research/B_SPIKE_R1_R2.md` (VBD has no rigid–rigid barrier; coupled ADMM exists).
- [ ] Freeze `spec.yaml`, record its SHA-256.
- [ ] Only then run B0 at 5 seeds × 1000 episodes and start B1.

## Caveats

- IndustReal code is NVIDIA **non-commercial**; we reuse the protocol and
  criteria, not the code, in any commercial path.
- The 72-gon is an approximation; results are for the proxy, not for the NIST
  part. Do not quote these numbers as NIST ATB1 results.
- `solref` is MuJoCo's soft contact, not a physical stiffness; this is exactly
  the B0 baseline the project is trying to replace.
