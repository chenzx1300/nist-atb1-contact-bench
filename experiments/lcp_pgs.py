"""LCP 教学复现：2 点接触刚性盒子，PGS 与 Newton(active-set) 的收敛对比。

模型：二维盒子 m=1, I=1e-3, 接触点 x=±0.2。
Delassus 矩阵 A_ij = 1/m + r_i r_j / I, b = 法向自由速度（重力步后为 -g*dt）。
LCP: w = A lam + b >= 0, lam >= 0, lam^T w = 0
"""

import numpy as np

m, I, a, g, dt = 1.0, 1e-3, 0.2, 9.81, 1e-3

A = np.array([[1 / m + a * a / I, 1 / m - a * a / I],
              [1 / m - a * a / I, 1 / m + a * a / I]])
bh = -g * dt * np.ones(2)

lam_exact = np.linalg.solve(A, -bh)
print("A =", A.tolist())
print("exact lambda =", lam_exact, " -> total normal impulse", lam_exact.sum())

# ---- PGS ----
lam = np.zeros(2)
res_pgs = []
for k in range(60):
    for i in range(2):
        w = A[i] @ lam + bh[i]
        lam[i] = max(0.0, lam[i] - w / A[i, i])
    w = A @ lam + bh
    res_pgs.append(np.linalg.norm(np.minimum(lam, w)))
print("PGS residual after 10/30/59 iters:", res_pgs[9], res_pgs[29], res_pgs[59])

rho = (A[0, 1] / A[0, 0]) ** 2
print("theoretical asymptotic rate (offdiag/diag)^2 =", rho)

# ---- Newton active set ----
act = np.array([True, True])
for _ in range(5):
    lam_n = np.zeros(2)
    lam_n[act] = np.linalg.solve(A[np.ix_(act, act)], -bh[act])
    if (lam_n[act] >= 0).all():
        break
    act &= lam_n >= 0
print("Newton active-set lambda =", lam_n, " total", lam_n.sum())

np.savez("lcp_case.npz", A=A, b=bh, lam_exact=lam_exact, res_pgs=np.array(res_pgs), rho=rho)
