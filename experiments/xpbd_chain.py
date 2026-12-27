"""XPBD 链：验证“刚度由 compliance 决定、与迭代次数解耦”。

8 段距离约束链，顶端固定，质量 1，重力 g，dt=1/60，单 substep。
每次迭代按 Gauss-Seidel 依次处理约束：
  dlam = -(C + alpha*lam) / (sum w + alpha),  alpha = 1/(k*dt^2)
测量最后一步的最大应变 |C|/L0。
"""

import numpy as np

N = 8
L0 = 0.1
g = 9.81
dt = 1.0 / 60.0
m = 1.0
STEPS = 240


def run(iterations, k, alpha_mode="compliance"):
    alpha = 1.0 / (k * dt * dt) if alpha_mode == "compliance" else 0.0
    x = np.zeros((N + 1, 2))
    x[:, 1] = -np.arange(N + 1) * L0
    v = np.zeros_like(x)
    w = np.full(N + 1, 1.0 / m)
    w[0] = 0.0  # anchored particle
    for step in range(STEPS):
        v[:, 1] -= g * dt
        v[0] = 0.0
        x_prev = x.copy()
        x = x + dt * v
        lam = np.zeros(N)
        for _ in range(iterations):
            for i in range(N):
                d = x[i + 1] - x[i]
                l = np.linalg.norm(d)
                C = l - L0
                n = d / l
                denom = w[i] + w[i + 1] + alpha
                dlam = -(C + alpha * lam[i]) / denom
                lam[i] += dlam
                x[i] -= w[i] * dlam * n
                x[i + 1] += w[i + 1] * dlam * n
        x[0] = x_prev[0]
        v = (x - x_prev) / dt
    d = np.diff(x, axis=0)
    strain = np.abs(np.linalg.norm(d, axis=1) - L0) / L0
    return strain.max()


import json
results = {}
for k in (1e3, 1e4, 1e6):
    results[str(k)] = [run(it, k) for it in (1, 2, 4, 8, 16, 32)]
results["hard"] = [run(it, 1e6, alpha_mode="hard") for it in (1, 2, 4, 8, 16, 32)]
for key, row in results.items():
    print(f"{key:>8}  strain vs iters(1,2,4,8,16,32): " + "  ".join(f"{s:.3e}" for s in row))
json.dump(results, open("xpbd_results.json", "w"), indent=1)
