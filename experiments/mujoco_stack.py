"""真实 MuJoCo (CPU) 实验：4 层箱子自由下落堆叠，对比 PGS / CG / Newton。

记录求解器每步实际迭代次数、过程中的最大穿透量、耗时。
"""

import json
import time

import mujoco
import numpy as np

TEMPLATE = """
<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    {boxes}
  </worldbody>
</mujoco>
"""


def make_xml(n=4):
    boxes = "\n".join(
        f'<body name="b{i}" pos="0 0 {0.3 + i * 0.15}"><freejoint/>'
        f'<geom type="box" size="0.05 0.05 0.05" density="500" friction="1 0.01 0.001"/></body>'
        for i in range(n)
    )
    return TEMPLATE.format(boxes=boxes)


def run(solver, iterations, n=4, steps=600):
    model = mujoco.MjModel.from_xml_string(make_xml(n))
    model.opt.solver = {"PGS": mujoco.mjtSolver.mjSOL_PGS,
                        "CG": mujoco.mjtSolver.mjSOL_CG,
                        "Newton": mujoco.mjtSolver.mjSOL_NEWTON}[solver]
    model.opt.iterations = iterations
    # keep MuJoCo default tolerance -> measure iterations actually needed
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    iters, max_pen = [], 0.0
    t0 = time.perf_counter()
    for _ in range(steps):
        mujoco.mj_step(model, data)
        iters.append(int(data.solver_niter[0]))
        z = data.qpos[2::7]
        pen = 0.05 - z[0]
        for i in range(n - 1):
            pen = max(pen, 0.1 - (z[i + 1] - z[i]))
        max_pen = max(max_pen, pen)
    wall = time.perf_counter() - t0
    z = data.qpos[2::7]
    final_pen = max(0.05 - z[0], *(0.1 - (z[i + 1] - z[i]) for i in range(n - 1)))
    return dict(mean_iters=float(np.mean(iters)), max_iters=float(np.max(iters)),
                max_pen_mm=max_pen * 1000.0, final_pen_mm=final_pen * 1000.0,
                wall_ms=wall / steps * 1000.0)


if __name__ == "__main__":
    rows = {}
    print(f"{'solver':7s} {'limit':>5s} {'mean_it':>8s} {'max_it':>7s} {'max_pen_mm':>10s} {'final_mm':>9s}")
    for solver in ("PGS", "CG", "Newton"):
        for it in (5, 20, 100):
            r = run(solver, it)
            rows[f"{solver}-{it}"] = r
            print(f"{solver:7s} {it:5d} {r['mean_iters']:8.1f} {r['max_iters']:7.0f} "
                  f"{r['max_pen_mm']:10.2f} {r['final_pen_mm']:9.2f}")
    json.dump(rows, open("mujoco_stack_results.json", "w"), indent=1)
