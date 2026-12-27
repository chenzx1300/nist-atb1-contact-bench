import numpy as np
import os


def _out(name):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'figures', name)


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 110,
})

GREEN = "#4d7c0f"
BLUE = "#1f6feb"
AMBER = "#b45309"
RED = "#c0392b"

# ---------- Fig 1: penalty vs barrier ----------
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))

g = np.linspace(0.04, 1.0, 500)          # gap in mm
gc = 1.0                                  # barrier cutoff mm
kappa = 6.0e3                             # N/mm^2-ish scale for display
pen = 5.0e3 * g                           # linear penalty, k = 5 kN/mm
bar = kappa * (g - gc) * (2*np.log(g/gc) + 1 - gc/g)
bar = np.clip(bar, 0, None)

ax = axes[0]
ax.plot(g, pen/1e3, color=BLUE, lw=2, label="penalty  F = k g")
ax.plot(g, bar/1e3, color=GREEN, lw=2, label="barrier  F = -dB/dg")
ax.axvline(0, color="#334155", lw=1)
ax.set_xlim(0, 1.0)
ax.set_ylim(0, 12)
ax.set_xlabel("gap  g  [mm]")
ax.set_ylabel("normal force  [kN]")
ax.set_title("(a) contact law: penalty is finite at g=0,\nbarrier diverges as g→0", fontsize=11)
ax.legend(frameon=False, loc="upper left")

# measured calibration curve
tau = np.array([0.002, 0.05])
keff = np.array([25.9, 5.38])             # kN/m
ax = axes[1]
ax.plot(tau*1000, keff, "o", color=RED, ms=8, label="measured K_eff")
ax.axhline(25.9, color=AMBER, ls="--", lw=1.5, label="ceiling ≈ 26 kN/m (dt=1 ms)")
ax.axhline(50, color="#64748b", ls=":", lw=1.5, label="target 50 kN/m (unreachable)")
ax.set_xscale("log")
ax.set_xticks([2, 5, 10, 20, 50])
ax.set_xticklabels(["2", "5", "10", "20", "50"])
ax.minorticks_off()
ax.set_xlim(1.5, 60)
ax.set_ylim(0, 60)
ax.set_xlabel("MuJoCo solref timeconst τ  [ms]")
ax.set_ylabel("realized stiffness  K_eff  [kN/m]")
ax.set_title("(b) solref is not stiffness: measured\nsaturation at 1 ms, m=0.333 kg", fontsize=11)
ax.legend(frameon=False, loc="upper right", fontsize=9)
fig.tight_layout()
fig.savefig(_out("rep_contact.svg"), bbox_inches="tight")
plt.close(fig)

# ---------- Fig 2: Drucker-Prager + mu(I) ----------
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
p = np.linspace(0, 120, 400)
mu = 0.45
for qc, c in [(0, "#94a3b8"), (15, BLUE), (35, GREEN)]:
    ax = axes[0]
    ax.plot(p, mu*p + qc, color=c, lw=2, label=f"q_c = {qc} kPa")
axes[0].set_xlim(0, 120)
axes[0].set_ylim(0, 90)
axes[0].set_xlabel("mean stress  p  [kPa]")
axes[0].set_ylabel("deviatoric stress  q  [kPa]")
axes[0].set_title("(a) Drucker–Prager with cohesion\nq = μ p + q_c", fontsize=11)
axes[0].legend(frameon=False)

I = np.logspace(-5, 2, 400)
mu1, mu2, I0 = 0.30, 0.65, 0.30
mui = mu1 + (mu2 - mu1) / (I0 / I + 1)
axes[1].plot(I, mui, color=GREEN, lw=2.2)
axes[1].axhline(mu1, color="#94a3b8", ls="--", lw=1)
axes[1].axhline(mu2, color="#94a3b8", ls="--", lw=1)
axes[1].text(2e-5, mu1+0.012, "μ1 (quasi-static)", fontsize=9, color="#475569")
axes[1].text(2e-5, mu2+0.012, "μ2 (rapid)", fontsize=9, color="#475569")
axes[1].set_xscale("log")
axes[1].set_xlim(1e-5, 1e2)
axes[1].set_ylim(0.25, 0.72)
axes[1].set_xlabel("inertial number  I = d_g γ̇ / √(p/ρ_s)")
axes[1].set_ylabel("effective friction  μ(I)")
axes[1].set_title("(b) rate-dependent friction μ(I)\n(adds μ1, μ2, I0 to the DP cone)", fontsize=11)
fig.tight_layout()
fig.savefig(_out("rep_dp.svg"), bbox_inches="tight")
plt.close(fig)

# ---------- Fig 3: ROM error / speedup (illustrative) ----------
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
r = np.arange(1, 41)
sigma = 1.0 / (r ** 1.6)
tail = np.sqrt(np.cumsum(sigma[::-1] ** 2)[::-1]) / np.sqrt(np.sum(sigma ** 2))
axes[0].semilogy(r, tail, "o-", color=BLUE, ms=3, lw=1.6)
axes[0].axhline(1e-3, color=AMBER, ls="--", lw=1.2)
axes[0].text(20, 1.4e-3, "1e-3 target", color=AMBER, fontsize=9)
axes[0].set_xlabel("reduced dimension  r")
axes[0].set_ylabel("relative projection error")
axes[0].set_title("(a) POD tail bound\n(illustrative spectrum, not measured)", fontsize=11)

m = np.linspace(0.02, 1.0, 100)
axes[1].plot(m*100, 1/m, color=GREEN, lw=2.2)
axes[1].set_xlabel("selected integration points  [% of elements]")
axes[1].set_ylabel("ideal speed-up  ×")
axes[1].set_title("(b) hyper-reduction ceiling\ncost ∝ m instead of n_elem", fontsize=11)
fig.tight_layout()
fig.savefig(_out("rep_rom.svg"), bbox_inches="tight")
plt.close(fig)

print("figures written")
