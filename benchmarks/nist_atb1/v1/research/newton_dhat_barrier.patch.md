# Proposal (untested): activation-distance (`d_hat`) log barrier for Newton VBD rigid–soft contact

Target file: `newton/_src/solvers/vbd/rigid_vbd_kernels.py`, function
`_evaluate_rigid_soft_contact_force_norm` (line ~2102 in v1.10.0.dev0, commit 26f4fbc).

Current law (k, r = particle radius):

    penetration_depth = collision_radius - distance
    if not use_log_barrier or collision_radius <= 0.0:
        return -k * penetration_depth, k
    tau = collision_radius * 0.5
    d_min = min(1e-5, 0.5 * tau)
    if tau > distance > d_min:
        k2 = tau * tau * k
        return -k2 / distance, k2 / (distance * distance)
    ...

Problem: the log tail only starts at `distance < r/2`, i.e. at penetration > r/2.
With the default cloth particle radius 3 mm it is a plain quadratic penalty for
0–1.4 mm of penetration (measured in `research/FLEX_PROBE_NEWTON.md`).

Proposal: add an explicit activation distance `d_hat` (IPC-style), independent of the
particle radius; `d_hat <= 0` keeps today's behaviour bit-for-bit.

```diff
 @wp.func
 def _evaluate_rigid_soft_contact_force_norm(
     distance: float,
     collision_radius: float,
     k: float,
     use_log_barrier: bool,
+    barrier_dhat: float = 0.0,
 ):
     """Return ``dE/dd`` and ``d2E/dd2`` for rigid-soft normal contact."""
+    if barrier_dhat > 0.0 and distance < barrier_dhat:
+        # IPC-style barrier with independent activation distance:
+        #   b(d) = -kappa (d_hat - d)^2 ln(d / d_hat)
+        # kappa is matched to the quadratic stiffness at penetration d_hat/2:
+        #   kappa = k / (0.5 * (2*ln2 - 0.5))
+        kappa = k / (0.5 * (2.0 * wp.log(2.0) - 0.5))
+        u = barrier_dhat - distance
+        dE = kappa * (2.0 * u * wp.log(distance / barrier_dhat) - u * u / distance)
+        d2E = kappa * (2.0 * wp.log(distance / barrier_dhat) - 4.0 * u / distance - u * u / (distance * distance))
+        return dE, d2E
     penetration_depth = collision_radius - distance
     ...
```

Threading (call sites in `rigid_vbd_kernels.py` ~2148/2242/2351 and their kernel
parameters; `solver_vbd.py` ~492/1029 and the launches at 1839/1920/4261/4610/4974):
add a `barrier_dhat: float = 0.0` field to `SolverVBD.__init__` and pass it down
alongside `rigid_soft_contact_use_log_barrier`.

Why it matters for our benchmark: with `d_hat = 0.1 mm` (the ATB1 clearance), the
contact is "hard" at the right scale without shrinking the particle radius (which
also changes the contact thickness, friction and the time step).  Numeric demo:
`benchmarks/nist_atb1/v1/sim/newton_barrier_dhat_demo.py`
(`results/newton_dhat_barrier_demo.json`): at `d_hat=100 µm`, `kappa=1e6` the force is
0.03 N at 1 µm, 119 N at 50 µm, 2374 N at 95 µm, → ∞ at 100 µm, while Newton's
quadratic (k=1e5) gives 0.1 / 5 / 9.5 / 10 N over the same range.
