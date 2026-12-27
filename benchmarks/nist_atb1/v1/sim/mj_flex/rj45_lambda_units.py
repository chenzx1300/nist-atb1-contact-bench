"""Units / total-load check for the MuJoCo IPC flex contact multiplier (flexvert_lambda).

Runs the rj45 insertion in both modes and records per step:
  default: sum over contacts of the normal force (mj_contactForce[0])
  ipc:     sum over flex vertices of flexvert_lambda (the header calls it the weighted sum
           of flex contact multipliers; the 4.1.0 changelog calls the pair multiplier the
           pair's normal force)
plus the actuator force, so the quasi-static hold phase gives a cheap consistency test:
the total normal load at the interface should track the actuator force (both in newtons).
Output: ../results/mj_flex_rj45_lambda_units.json
"""
import json
import os

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = 0.0162
RAMP_S = 0.3
HOLD_S = 1.2


def run(model_path, label):
    m = mujoco.MjModel.from_xml_path(model_path)
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "ready")
    mujoco.mj_resetDataKeyframe(m, d, key)
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    n_steps = int(round((RAMP_S + HOLD_S) / dt))
    act_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "insert")

    rows = []
    for k in range(n_steps):
        t = k * dt
        d.ctrl[0] = TARGET * min(1.0, t / RAMP_S)
        mujoco.mj_step(m, d)
        f_sum = 0.0
        for i in range(d.ncon):
            arr = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, arr)
            f_sum += abs(arr[0])
        lam = d.flexvert_lambda
        lam_sum = float(np.abs(lam).sum()) if lam is not None else 0.0
        lam_max = float(np.abs(lam).max()) if lam is not None else 0.0
        rows.append({"t": round(t, 3), "ncon": int(d.ncon),
                     "contact_force_sum_n": round(f_sum, 3),
                     "lambda_sum_n": round(lam_sum, 3),
                     "lambda_max_n": round(lam_max, 3),
                     "actuator_force_n": round(float(d.actuator_force[act_id]), 3)})
    hold = [r for r in rows if r["t"] >= RAMP_S]
    peak_lam = max(rows, key=lambda r: r["lambda_sum_n"])
    peak_cf = max(rows, key=lambda r: r["contact_force_sum_n"])
    peak_act = max(rows, key=lambda r: abs(r["actuator_force_n"]))
    out = {
        "label": label, "model": os.path.basename(model_path),
        "peak_lambda_sum_n": peak_lam["lambda_sum_n"], "peak_lambda_sum_t": peak_lam["t"],
        "peak_contact_force_sum_n": peak_cf["contact_force_sum_n"], "peak_contact_force_sum_t": peak_cf["t"],
        "peak_actuator_force_n": abs(peak_act["actuator_force_n"]), "peak_actuator_force_t": peak_act["t"],
        "mean_lambda_sum_hold_n": round(float(np.mean([r["lambda_sum_n"] for r in hold])), 3),
        "mean_contact_force_sum_hold_n": round(float(np.mean([r["contact_force_sum_n"] for r in hold])), 3),
        "mean_actuator_force_hold_n": round(float(np.mean([abs(r["actuator_force_n"]) for r in hold])), 3),
        "sample_rows": rows[::50],
    }
    return out


def main():
    out = [run(os.path.join(HERE, "rj45_v41.xml"), "default_flex_contact"),
           run(os.path.join(HERE, "rj45_ipc.xml"), "ipc_2d_barrier")]
    for o in out:
        print(json.dumps({k: v for k, v in o.items() if k != "sample_rows"}, ensure_ascii=False))
    dest = os.path.join(HERE, "..", "..", "results", "mj_flex_rj45_lambda_units.json")
    with open(dest, "w") as f:
        json.dump({"task": "rj45 insertion: total normal load check (contact-force sum vs flexvert_lambda sum) vs actuator force",
                   "note": "lambda units test: header says weighted sum of flex contact multipliers; if newtons, sum should track the actuator force in the hold phase",
                   "rows": out}, f, indent=1)
    print("saved", os.path.abspath(dest))


if __name__ == "__main__":
    main()
