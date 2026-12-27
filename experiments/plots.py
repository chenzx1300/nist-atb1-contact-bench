"""生成 HTML 文档所需的全部图表 (SVG)。"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

GREEN = "#76b900"
BLUE = "#1f6feb"
ORANGE = "#d97706"
RED = "#c0392b"
GREY = "#6b7280"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"../docs/figures/{name}.svg", format="svg", bbox_inches="tight")
    fig.savefig(f"/tmp/{name}.png", format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- LCP / PGS
d = np.load("lcp_case.npz")
res = d["res_pgs"]
rho = float(d["rho"])
fig, ax = plt.subplots(figsize=(6.4, 3.7))
k = np.arange(1, len(res) + 1)
ax.semilogy(k, res, color=BLUE, lw=2, marker="o", ms=3, label="PGS residual")
model = res[0] * rho ** (k - 1)
ax.semilogy(k, model, "--", color=GREY, lw=1.2, label=r"$\rho^{k-1}$  ($\rho=%.3f$)" % rho)
ax.axhline(1e-6, color=GREEN, lw=1, ls=":")
ax.text(2, 1.6e-6, "1e-6 tolerance", color=GREEN, fontsize=8)
ax.annotate("Newton (active set):\nexact solution in 1 step", xy=(2, 1e-9), xytext=(22, 2e-7),
            fontsize=8, color=RED,
            arrowprops=dict(arrowstyle="->", color=RED, lw=1))
ax.scatter([1.5], [3e-10], color=RED, s=40, zorder=5)
ax.set_xlim(0, 61)
ax.set_ylim(1e-10, 3e-1)
ax.set_xlabel("iteration k")
ax.set_ylabel(r"$\| \min(\lambda, w) \|_\infty$")
ax.set_title("Two-point contact LCP: PGS vs. Newton (analytic model)")
ax.legend(loc="upper right", frameon=False, fontsize=8)
save(fig, "lcp_pgs")

# ------------------------------------------------------------- MuJoCo stack
rows = json.load(open("mujoco_stack_results.json"))
solvers = ["PGS", "CG", "Newton"]
limits = [5, 20, 100]
colors = [BLUE, ORANGE, GREEN]
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))
width = 0.26
for j, (s, c) in enumerate(zip(solvers, colors)):
    vals = [rows[f"{s}-{l}"]["mean_iters"] for l in limits]
    xs = np.arange(len(limits)) + (j - 1) * width
    axes[0].bar(xs, vals, width, label=s, color=c)
    for x, v in zip(xs, vals):
        axes[0].text(x, v + 1.5, f"{v:.1f}" if v < 3 else f"{v:.0f}", ha="center", fontsize=7)
    pen = [rows[f"{s}-{l}"]["final_pen_mm"] for l in limits]
    xs2 = np.arange(len(limits)) + (j - 1) * width
    axes[1].bar(xs2, pen, width, label=s, color=c)
    for x, v in zip(xs2, pen):
        axes[1].text(x, v + 0.04, f"{v:.2f}", ha="center", fontsize=7)
axes[0].set_xticks(np.arange(len(limits)))
axes[0].set_xticklabels([f"cap {l}" for l in limits])
axes[0].set_ylabel("mean solver iterations per step")
axes[0].set_title("iterations actually needed")
axes[0].legend(frameon=False, fontsize=8)
axes[0].set_ylim(0, 55)
axes[1].set_xticks(np.arange(len(limits)))
axes[1].set_xticklabels([f"cap {l}" for l in limits])
axes[1].set_ylabel("final penetration (mm)")
axes[1].set_title("resting penetration (soft contact)")
axes[1].set_ylim(0, 2.6)
fig.suptitle("4-box stack (MuJoCo 4.1, CPU): Newton vs CG vs PGS", fontsize=11)
fig.tight_layout()
fig.savefig("../docs/figures/mujoco_iters.svg", format="svg", bbox_inches="tight")
fig.savefig("/tmp/mujoco_iters.png", format="png", dpi=140, bbox_inches="tight")
plt.close(fig)
print("wrote mujoco_iters")

# ------------------------------------------------------------------- XPBD
xp = json.load(open("xpbd_results.json"))
its = np.array([1, 2, 4, 8, 16, 32])
fig, ax = plt.subplots(figsize=(6.4, 3.7))
styles = [
    ("1000.0", r"$\alpha = 1/k,\ k=10^3$ N/m", GREEN, "-"),
    ("10000.0", r"$\alpha = 1/k,\ k=10^4$ N/m", BLUE, "-"),
    ("1000000.0", r"$\alpha = 1/k,\ k=10^6$ N/m", ORANGE, "-"),
    ("hard", r"$\alpha = 0$ (plain PBD)", RED, "--"),
]
for key, label, c, ls in styles:
    ax.loglog(its, xp[key], ls, color=c, marker="o", ms=4, lw=1.8, label=label)
ax.set_xlabel("Gauss-Seidel iterations per substep")
ax.set_ylabel(r"max strain $|C|/L_0$")
ax.set_title("XPBD chain: stiffness is set by compliance, not by iteration count")
ax.set_xticks(its)
ax.set_xticklabels([str(i) for i in its])
ax.legend(frameon=False, fontsize=8)
save(fig, "xpbd")
