"""W4 demo: an IPC-style log barrier whose activation distance d_hat is a free parameter
(decoupled from the particle radius) vs Newton's current rigid-soft contact law.

Newton (rigid_vbd_kernels.py:2102) uses (k, r): quadratic -k*(r-d) for d >= tau=r/2,
log tail -k*tau^2/d for d_min < d < tau.  With r = 3 mm the log tail only starts at
1.5 mm penetration, so at 0.1 mm clearance it is a plain penalty.

Proposed law (independent d_hat, same form as IPC):
    b(d)  = -kappa * (d_hat - d)^2 * ln(d / d_hat)      for d < d_hat, else 0
    db/dd = kappa * (2*(d_hat - d)*ln(d/d_hat) - (d_hat - d)^2/d)

This script prints the contact normal force (db/dd, N) for penetration depths 1..200 um
at d_hat = 100 um, kappa = 1e6 (tuned so F(50 um) matches Newton's quadratic with k=1e5),
and Newton's own quadratic for reference.  Pure numpy; no Newton import needed.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def newton_quad(d, r=0.003, k=1e5):
    """Newton VBD rigid-soft normal force (distance-form) for penetration r-d >= 0."""
    pen = r - d
    return -k * pen


def dhat_barrier_force(pen, d_hat=1e-4, kappa=1e6):
    d = d_hat - pen
    if d >= d_hat:
        return 0.0
    if d <= 1e-9 * d_hat:
        return float("inf")
    dE = kappa * (2.0 * (d_hat - d) * math.log(d / d_hat) - (d_hat - d) ** 2 / d)
    return -dE  # positive = repulsive


def main():
    pens = [1, 5, 10, 20, 50, 80, 90, 95, 100, 150, 200]
    rows = []
    for p_um in pens:
        pen = p_um * 1e-6
        r = 0.003
        f_newton = abs(newton_quad(r - pen))
        f_bar = dhat_barrier_force(pen)
        rows.append({"penetration_um": p_um, "newton_quadratic_k1e5_N": round(f_newton, 4),
                     "dhat_barrier_d100um_k1e6_N": None if math.isinf(f_bar) else round(f_bar, 4)})
    print("pen(um) | Newton quadratic k=1e5 (N) | IPC-style d_hat=100um barrier (N)")
    for r_ in rows:
        print(f"{r_['penetration_um']:7d} | {r_['newton_quadratic_k1e5_N']:24.4f} | {r_['dhat_barrier_d100um_k1e6_N']}")
    dest = os.path.join(HERE, "..", "results", "newton_dhat_barrier_demo.json")
    with open(dest, "w") as f:
        json.dump({"law": "b(d) = -kappa (d_hat - d)^2 ln(d/d_hat), d < d_hat (IPC-style, d_hat independent of radius)",
                   "note": "kappa=1e6 chosen so F(50 um) ~ Newton quadratic at k=1e5; Newton's log tail starts at r/2 = 1.5 mm for r=3 mm",
                   "rows": rows}, f, indent=1)
    print("saved", os.path.abspath(dest))


if __name__ == "__main__":
    main()
