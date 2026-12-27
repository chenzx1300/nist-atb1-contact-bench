"""Check Newton's VBD rigid-soft contact normal law: quadratic penalty vs log barrier.

Calls Newton's own wp.func `_evaluate_rigid_soft_contact_force_norm` (rigid_vbd_kernels.py:2102)
for penetration depths 1 um .. 2.5 mm at particle radius r = 3 mm, k = 1e5, and prints
where the two branches differ.  Usage:
    .venv/bin/python benchmarks/nist_atb1/v1/sim/newton_barrier_law_check.py
"""
import numpy as np
import warp as wp

from newton._src.solvers.vbd.rigid_vbd_kernels import _evaluate_rigid_soft_contact_force_norm as fn


@wp.kernel
def eval_law(d: wp.array(dtype=wp.float32), r: float, k: float, flag: int, out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    f, _ = fn(d[i], r, k, flag == 1)
    out[i] = f


def main():
    r = 0.003
    k = 1e5
    pens = np.array([1, 10, 50, 100, 500, 1000, 1400, 1600, 2000, 2500], dtype=np.float32) * 1e-6
    d = wp.array(r - pens, dtype=wp.float32)
    o0 = wp.zeros(len(pens), dtype=wp.float32)
    o1 = wp.zeros(len(pens), dtype=wp.float32)
    wp.launch(eval_law, len(pens), inputs=[d, r, k, 0], outputs=[o0], device="cpu")
    wp.launch(eval_law, len(pens), inputs=[d, r, k, 1], outputs=[o1], device="cpu")
    a = o0.numpy()
    b = o1.numpy()
    print("r=3 mm, k=1e5  (tau = r/2 = 1.5 mm)")
    print("pen_um |  quadratic dE/dd (N) | log-barrier dE/dd (N) | differs")
    for p, x, y in zip(pens * 1e6, a, b):
        print(f"{p:8.1f} | {x:20.4f} | {y:20.4f} | {'yes' if abs(x - y) > 1e-12 else 'no'}")


if __name__ == "__main__":
    main()
