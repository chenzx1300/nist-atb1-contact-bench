"""Minimal NIST-ATB1-like 4 mm peg-in-hole proxy in MuJoCo.

Purpose: check whether a 0.104 mm diametral clearance is representable with
MuJoCo primitive contacts, and produce a B0 (soft-constraint) baseline of
penetration / axial force / jam for the evaluation spec.

NOT the official NIST part: the hole is a 72-gon of boxes whose inradius is
2.052 mm (peg radius 2.000 mm), so the flat-to-peg diametral clearance is
0.104 mm. The polygonal approximation is part of the experiment: if the
facets dominate, we learn that a triangle-mesh/barrier path is required.
"""
import argparse
import json
import math
import os

import mujoco
import numpy as np

R_PEG = 0.002000          # 4 mm peg radius
CLEAR_D = 0.000104        # diametral clearance
R_HOLE = R_PEG + CLEAR_D / 2.0
N_SEG = 72
WALL_T = 0.00030          # radial thickness
WALL_H = 0.0040           # plate thickness
WALL_W = 2 * math.pi * R_HOLE / N_SEG * 1.15   # tangential width + overlap
PEG_HALF_L = 0.0050


def build_xml() -> str:
    walls = []
    rc = R_HOLE + WALL_T / 2.0
    for i in range(N_SEG):
        th = 2 * math.pi * i / N_SEG
        x, y = rc * math.cos(th), rc * math.sin(th)
        walls.append(
            f'<body name="wall{i}" pos="{x:.9f} {y:.9f} {-WALL_H/2:.9f}" '
            f'euler="0 0 {th:.9f}">'
            f'<geom type="box" size="{WALL_T/2:.9f} {WALL_W/2:.9f} {WALL_H/2:.9f}" '
            f'friction="0.5 0.005 0.0001" solref="0.02 1" solimp="0.9 0.95 0.001" '
            f'rgba="0.55 0.6 0.65 1"/></body>'
        )
    walls = "\n    ".join(walls)
    return f"""<mujoco model="peg_hole_proxy">
  <option timestep="0.0001" integrator="implicitfast" cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <worldbody>
    <light pos="0 0 0.3" dir="0 0 -1" diffuse="0.6 0.6 0.6"/>
    <light pos="0.02 -0.02 0.04" dir="-0.5 0.5 -1" diffuse="1 1 1"/>
    <body name="plate" pos="0 0 0">
      <geom type="plane" size="0.1 0.1 0.01" pos="0 0 -0.0042" rgba="0.18 0.18 0.2 1"/>
      {walls}
    </body>
    <body name="peg" pos="0 0 0">
      <joint name="jx" type="slide" axis="1 0 0" damping="0.001"/>
      <joint name="jy" type="slide" axis="0 1 0" damping="0.001"/>
      <joint name="jz" type="slide" axis="0 0 1" damping="0.001"/>
      <geom name="peg_geom" type="cylinder" size="{R_PEG:.9f} {PEG_HALF_L:.9f}" pos="0 0 {PEG_HALF_L:.9f}"
            density="7800" friction="0.5 0.005 0.0001" solref="0.02 1" solimp="0.9 0.95 0.001"
            rgba="0.85 0.55 0.2 1"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="jx" kp="2000" kv="5" ctrlrange="-0.002 0.002"/>
    <position joint="jy" kp="2000" kv="5" ctrlrange="-0.002 0.002"/>
    <position joint="jz" kp="2000" kv="5" ctrlrange="-0.006 0.012"/>
  </actuator>
</mujoco>"""


def run(offset_mm: float, speed_mm_s: float, duration_s: float = 3.0):
    model = mujoco.MjModel.from_xml_string(build_xml())
    data = mujoco.MjData(model)
    peg_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "peg_geom")

    # initial pose: peg centred at (offset, 0), bottom 10 mm above the plate
    data.qpos[0] = offset_mm * 1e-3
    data.qpos[1] = 0.0
    data.qpos[2] = 0.010
    mujoco.mj_forward(model, data)

    z0 = 0.010
    z_end = -0.0030
    speed = speed_mm_s * 1e-3
    n_steps = int(duration_s / model.opt.timestep)

    max_pen = 0.0
    max_force = 0.0
    force_sum = 0.0
    force_n = 0
    jam = False
    jam_t = None
    last_progress_t = 0.0
    last_progress_z = data.qpos[2]
    inserted_at = None

    for k in range(n_steps):
        t = k * model.opt.timestep
        z_cmd = max(z_end, z0 - speed * t)
        data.ctrl[0] = offset_mm * 1e-3
        data.ctrl[1] = 0.0
        data.ctrl[2] = z_cmd
        mujoco.mj_step(model, data)

        # contacts involving the peg
        for i in range(data.ncon):
            c = data.contact[i]
            if peg_gid not in (c.geom1, c.geom2):
                continue
            pen = -c.dist
            if pen > max_pen:
                max_pen = pen
            arr = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, arr)
            f = abs(arr[0])
            max_force = max(max_force, f)
            force_sum += f
            force_n += 1

        # jam: no progress for 0.5 s while pushing with >5 N
        if t - last_progress_t > 0.5:
            if abs(data.qpos[2] - last_progress_z) < 0.05e-3 and max_force > 5.0:
                jam = True
                jam_t = t
                break
            last_progress_t = t
            last_progress_z = data.qpos[2]

        if inserted_at is None and data.qpos[2] <= -0.0025:
            inserted_at = t

    depth_mm = max(0.0, -data.qpos[2]) * 1e3
    result = {
        "offset_mm": offset_mm,
        "speed_mm_s": speed_mm_s,
        "dt": model.opt.timestep,
        "final_z_mm": data.qpos[2] * 1e3,
        "depth_mm": depth_mm,
        "max_penetration_um": max_pen * 1e6,
        "max_contact_force_n": max_force,
        "mean_contact_force_n": (force_sum / force_n) if force_n else 0.0,
        "jam": jam,
        "jam_time_s": jam_t,
        "inserted_at_s": inserted_at,
        "strict_success": bool(depth_mm >= 2.5 and abs(data.qpos[0] - offset_mm * 1e-3) < 0.5e-3),
        "ncon_final": int(data.ncon),
    }
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offsets", default="0,0.02,0.05")
    ap.add_argument("--speeds", default="5")
    ap.add_argument("--out", default="benchmarks/nist_atb1/v1/results/b0_proxy.json")
    args = ap.parse_args()
    rows = []
    for off in [float(x) for x in args.offsets.split(",")]:
        for sp in [float(x) for x in args.speeds.split(",")]:
            r = run(off, sp)
            rows.append(r)
            print(json.dumps(r, ensure_ascii=False))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"model": "peg4_proxy_72gon", "clearance_mm": CLEAR_D * 1e3,
                   "results": rows}, f, indent=2)
    print("wrote", args.out)
