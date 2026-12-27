"""Demo: penetration-space IPC-style log barrier with a free activation distance d_hat.

Newton's VBD rigid-soft contact (rigid_vbd_kernels.py) only sees penetrating contacts
(distance < particle radius) and its log tail starts at penetration > r/2.  This script
prints the normal contact force for penetration 1..99 um with

    E(pen) = -kappa * pen^2 * ln(1 - pen / d_hat),   kappa = k / (2 (ln 2 + 0.5))

matched to the quadratic penalty k at pen = d_hat/2, for d_hat = 100 um, k = 1e5.
The same formula is what the patched Newton kernel (`barrier_dhat` > 0) returns.
Pure numpy; no Newton import needed.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def quad_force(pen, k=1e5):
    return k * pen


def dhat_barrier_force(pen, d_hat=1e-4, k=1e5):
    if pen <= 0.0:
        return 0.0
    h = d_hat - pen
    if h <= 0.0:
        h = 1e-9 * d_hat
    kappa = k / (2.0 * (math.log(2.0) + 0.5))
    ln = math.log(d_hat / h)
    return kappa * (2.0 * pen * ln + pen * pen / h)


def main():
    pens = [1, 5, 10, 20, 50, 80, 90, 95, 99]
    rows = []
    for p_um in pens:
        pen = p_um * 1e-6
        rows.append({"penetration_um": p_um,
                     "newton_quadratic_k1e5_N": round(quad_force(pen), 4),
                     "dhat_barrier_d100um_N": round(dhat_barrier_force(pen), 4)})
    print("pen(um) | Newton quadratic k=1e5 (N) | d_hat=100 um barrier (N)")
    for r in rows:
        print(f"{r['penetration_um']:7d} | {r['newton_quadratic_k1e5_N']:24.4f} | {r['dhat_barrier_d100um_N']}")
    dest = os.path.join(HERE, "..", "results", "newton_dhat_barrier_demo.json")
    with open(dest, "w") as f:
        json.dump({"law": "E(pen) = -kappa * pen^2 * ln(1 - pen/d_hat), kappa = k/(2(ln2+0.5)) (matched at pen=d_hat/2)",
                   "note": "penetration-space barrier; Newton's own log tail starts at r/2 = 1.5 mm for r=3 mm",
                   "rows": rows}, f, indent=1)
    print("saved", os.path.abspath(dest))


if __name__ == "__main__":
    main()
