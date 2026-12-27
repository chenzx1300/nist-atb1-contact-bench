"""soft_seal_insert impact test: the 2D-flex seal starts right above the channel and is
given a downward initial velocity (no pusher, so contacts are flex <-> static boxes only,
which is exactly what the ipc flag covers).

Expected lesson: at high impact speed the default soft flex contact tunnels through the
0.5 mm-thick channel walls, while the ipc mode (AL + CCD) holds.

Usage: .venv/bin/python benchmarks/nist_atb1/v1/sim/mj_flex/seal_impact.py
"""
import json
import os
import re
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seal_bench as S  # noqa: E402


def drop_xml(ipc):
    x = S.build_xml(ipc, z0=0.0132)
    x = re.sub(r'<body name="pusher".*?</body>', '', x, flags=re.S)
    x = re.sub(r'<actuator>.*?</actuator>', '', x, flags=re.S)
    return x


def run(v0, ipc, n_steps=150):
    m = mujoco.MjModel.from_xml_string(drop_xml(ipc))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    d.qvel[:] = 0
    d.qvel[2::3] = v0          # 2D float grid dof=full: z slide dof of every vertex
    maxpen = 0.0
    maxf = 0.0
    for _ in range(n_steps):
        mujoco.mj_step(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            maxpen = max(maxpen, -c.dist)
            a = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, a)
            maxf = max(maxf, abs(a[0]))
    lam = float(np.abs(d.flexvert_lambda).max()) if d.flexvert_lambda is not None else 0.0
    return {
        "v0_m_s": v0, "ipc": bool(ipc),
        "zmin_mm": round(float(d.flexvert_xpos[:, 2].min()) * 1e3, 2),
        "ymax_mm": round(float(np.abs(d.flexvert_xpos[:, 1]).max()) * 1e3, 2),
        "max_penetration_um": round(maxpen * 1e6, 1),
        "peak_contact_force_n": round(maxf, 2),
        "lambda_max": round(lam, 3),
        "ncon_end": int(d.ncon),
    }


def main():
    rows = []
    for v0 in (-0.5, -1.5):
        for ipc in (False, True):
            r = run(v0, ipc)
            rows.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    dest = os.path.join(HERE, "..", "..", "results", "soft_seal_impact.json")
    with open(dest, "w") as f:
        json.dump({"task": "soft_seal_insert impact test (no pusher, seal with initial downward velocity)",
                   "note": "channel walls 1 mm thick, top z=12 mm; seal 49.5x13.5 mm, 48 verts, dt 2 ms, 0.3 s",
                   "rows": rows}, f, indent=1)
    print("saved", os.path.abspath(dest))


if __name__ == "__main__":
    main()
