"""RJ45 flexible-latch insertion: default MuJoCo flex contact vs experimental 2D IPC mode.

Model: MuJoCo official `model/flex/rj45.xml` (Apache-2.0, DeepMind), copied to sim/mj_flex/:
  rj45_v41.xml  - as upstream but with the <flex><contact ipc="true"/></default> block removed
                  (that attribute is MuJoCo-main only and rejected by 4.1.0)
  rj45_ipc.xml  - same + <flag ipc="enable"/> inside <option>

Drive: position actuator `insert` (slide, kp=4000, forcerange +-80 N) ramps 0 -> 0.0162 m in 0.3 s
and holds for 1.2 s (keyframe `insert` ctrl value).  Gravity is 0 in the model (bench fixture).

Metrics per run: final insert displacement, max penetration (all contacts), peak contact
normal force, peak actuator force, time-to-seat, wall time, ms/step.
"""
import json
import os
import sys
import time

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = 0.0162
RAMP_S = 0.3
HOLD_S = 1.2


def run(model_path, label, record=False):
    m = mujoco.MjModel.from_xml_path(model_path)
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "ready")
    mujoco.mj_resetDataKeyframe(m, d, key)
    mujoco.mj_forward(m, d)

    dt = m.opt.timestep
    n_steps = int(round((RAMP_S + HOLD_S) / dt))
    act_insert = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "insert")
    qadr = m.jnt_qposadr[act_insert]
    act_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "insert")

    max_pen_um = 0.0
    peak_contact_f = 0.0
    peak_act_f = 0.0
    max_ncon = 0
    max_nefc = 0
    max_lam = 0.0
    max_lam_vertices = 0
    seat_step = None
    trace = []
    t0 = time.time()
    for k in range(n_steps):
        t = k * dt
        d.ctrl[0] = TARGET * min(1.0, t / RAMP_S)
        mujoco.mj_step(m, d)
        pen = 0.0
        fmax = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            pen = max(pen, -c.dist)
            arr = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, arr)
            fmax = max(fmax, abs(arr[0]))
        max_pen_um = max(max_pen_um, pen * 1e6)
        peak_contact_f = max(peak_contact_f, fmax)
        peak_act_f = max(peak_act_f, abs(d.actuator_force[act_id]))
        max_ncon = max(max_ncon, d.ncon)
        max_nefc = max(max_nefc, d.nefc)
        lam = d.flexvert_lambda
        if lam is not None:
            lam_max = float(np.abs(lam).max())
            lam_nz = int((np.abs(lam) > 1e-9).sum())
            max_lam = max(max_lam, lam_max)
            max_lam_vertices = max(max_lam_vertices, lam_nz)
        pos = d.qpos[qadr]
        if seat_step is None and pos >= 0.015:
            seat_step = k
        if record and k % max(1, int(round(0.01 / dt))) == 0:
            trace.append([round(t, 3), round(float(pos), 5), round(pen * 1e6, 2), round(fmax, 3),
                          round(float(d.actuator_force[act_id]), 3)])
    wall = time.time() - t0
    out = {
        "label": label,
        "model": os.path.basename(model_path),
        "ipc_flag": bool(m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_IPC)),
        "timestep_s": dt,
        "steps": n_steps,
        "final_insert_mm": round(float(d.qpos[qadr]) * 1e3, 3),
        "seated_15mm": bool(d.qpos[qadr] >= 0.015),
        "seat_time_s": None if seat_step is None else round(seat_step * dt, 3),
        "max_penetration_um": round(max_pen_um, 2),
        "peak_contact_force_n": round(peak_contact_f, 2),
        "peak_actuator_force_n": round(peak_act_f, 2),
        "max_ncon": int(max_ncon),
        "max_nefc": int(max_nefc),
        "max_flexvert_lambda": round(max_lam, 4),
        "max_active_contact_vertices": int(max_lam_vertices),
        "wall_s": round(wall, 2),
        "ms_per_step": round(wall / n_steps * 1e3, 3),
    }
    if record:
        out["trace"] = trace
    return out


def main():
    out = []
    for label, f in (("default_flex_contact", "rj45_v41.xml"), ("ipc_2d_barrier", "rj45_ipc.xml")):
        r = run(os.path.join(HERE, f), label, record=True)
        out.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}, ensure_ascii=False), flush=True)
    dest = os.path.join(HERE, "..", "..", "results", "mj_flex_rj45_ipc.json")
    with open(dest, "w") as fh:
        json.dump({"task": "MuJoCo model/flex/rj45.xml insertion, soft flex contact vs 2D IPC flag",
                   "note": "3D flex model, radius 60 um, dt 2 ms, insert ctrl ramp 0->16.2 mm in 0.3 s, hold 1.2 s",
                   "rows": out}, fh, indent=1)
    print("saved", os.path.abspath(dest))


if __name__ == "__main__":
    main()
