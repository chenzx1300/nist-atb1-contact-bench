"""soft_seal_insert v0 — a minimal flexible-seal press-into-channel task (MuJoCo 4.1 flex).

Geometry (metres):
  channel: floor box z in [0, 0.001]; two side walls (inner faces y = +-0.005, top z = 0.012),
           formed by boxes of half-size (0.030, 0.0005, 0.006) at y = +-0.0055, centred z = 0.006.
  seal   : 2D flex grid, 12 x 4 cells, spacing 4.5 mm  -> 49.5 mm x 13.5 mm, thickness 1 mm
           (flexcomp type=grid dim=2 dof=full radius=0.0005), starts flat at z = 0.0126
           resting on the wall tops (it is wider than the 10 mm slot).
  pusher : kinematic box (slide joint, position actuator) descends 0 -> press the seal into the slot.

Two contact models:
  default  - MuJoCo flex contacts as soft penalty (solver contact rows)
  ipc      - <flag ipc="enable"/> (experimental AL + CCD mode; 2D flex contact solved internally)

Metrics: pusher depth, seal bottom depth (how far the seal went into the channel), max
penetration + peak contact force (default), flex contact multiplier lambda (ipc), wall time.
"""
import json
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))

FLEX_BLOCK = """
    <flexcomp name="seal" type="grid" dim="2" dof="full" count="12 4 1" spacing="0.0045 0.0045 0.0045"
              pos="0 0 {z0}" radius="0.0005" mass="0.05" material="rubber" flatskin="true">
      <contact condim="3" friction="0.8" selfcollide="none" contype="1" conaffinity="2" margin="0.001" gap="0.001"/>
      <elasticity young="2e6" poisson="0.4" damping="0.01" thickness="0.001" elastic2d="both"/>
    </flexcomp>"""


def build_xml(ipc=False, z0=0.0126 + 0.0006):
    xml = f"""<mujoco model="soft_seal_insert">
  <option timestep="0.002" integrator="discrete" solver="Newton" iterations="100" gravity="0 0 -9.81">
    {'<flag ipc="enable"/>' if ipc else ''}
  </option>
  <size memory="200M"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <asset>
    <material name="rubber" rgba="0.15 0.17 0.20 1"/>
    <material name="metal" rgba="0.55 0.60 0.66 1"/>
    <material name="steel" rgba="0.75 0.78 0.82 1"/>
  </asset>
  <worldbody>
    <light pos="0.05 -0.1 0.35" dir="-0.2 0.4 -1" directional="true" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="box" size="0.08 0.06 0.0005" pos="0 0 0.0005" material="metal" contype="2" conaffinity="1" margin="0.001"/>
    <geom name="wall_l" type="box" size="0.030 0.0005 0.006" pos="0 -0.0055 0.006" material="metal" contype="2" conaffinity="1" margin="0.001"/>
    <geom name="wall_r" type="box" size="0.030 0.0005 0.006" pos="0  0.0055 0.006" material="metal" contype="2" conaffinity="1" margin="0.001"/>
    <body name="pusher" pos="0 0 0.030">
      <joint name="press" type="slide" axis="0 0 1" damping="20"/>
      <geom name="pusher_geom" type="box" size="0.024 0.004 0.002" material="steel" contype="2" conaffinity="1" margin="0.001"/>
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
    </body>
{FLEX_BLOCK.format(z0=z0)}
  </worldbody>
  <actuator>
    <position name="press" joint="press" kp="5000" kv="60" forcerange="-120 120"/>
  </actuator>
</mujoco>"""
    return xml


def run(ipc=False, press_depth=0.020, ramp_s=0.5, hold_s=0.3, record_trace=False):
    xml = build_xml(ipc=ipc)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    n = int(round((ramp_s + hold_s) / dt))
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "press")
    qadr = m.jnt_qposadr[jid]
    z_start = float(d.qpos[qadr])
    max_pen_um = 0.0
    max_pen_static_um = 0.0   # flex vs floor / walls (static geoms: solved by IPC when the flag is on)
    max_pen_pusher_um = 0.0   # flex vs the moving pusher (always constraint rows, even under ipc)
    peak_f = 0.0
    peak_act = 0.0
    max_lam = 0.0
    max_lam_nz = 0
    trace = []
    t0 = time.time()
    for k in range(n):
        t = k * dt
        d.ctrl[0] = z_start - press_depth * min(1.0, t / ramp_s)
        mujoco.mj_step(m, d)
        pen = 0.0
        fmax = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            p_um = -c.dist * 1e6
            pen = max(pen, -c.dist)
            gnames = {(m.geom(g).name if g >= 0 else "FLEX") for g in (c.geom1, c.geom2)}
            if "pusher_geom" in gnames:
                max_pen_pusher_um = max(max_pen_pusher_um, p_um)
            else:
                max_pen_static_um = max(max_pen_static_um, p_um)
            arr = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, arr)
            fmax = max(fmax, abs(arr[0]))
        max_pen_um = max(max_pen_um, pen * 1e6)
        peak_f = max(peak_f, fmax)
        peak_act = max(peak_act, abs(d.actuator_force[0]))
        if d.flexvert_lambda is not None:
            lam = np.abs(d.flexvert_lambda)
            max_lam = max(max_lam, float(lam.max()))
            max_lam_nz = max(max_lam_nz, int((lam > 1e-9).sum()))
        if record_trace and k % int(round(0.01 / dt)) == 0:
            trace.append([round(t, 3), round(float(z_start - d.qpos[qadr]) * 1e3, 2),
                          round(float(d.flexvert_xpos[:, 2].min()) * 1e3, 2), round(fmax, 2),
                          round(pen * 1e6, 1), round(max_lam, 3)])
    wall = time.time() - t0
    zmin_mm = float(d.flexvert_xpos[:, 2].min()) * 1e3
    ymax_mm = float(np.abs(d.flexvert_xpos[:, 1]).max()) * 1e3
    out = {
        "label": "ipc" if ipc else "default",
        "ipc_flag": bool(m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_IPC)),
        "presser_depth_mm": round(press_depth * 1e3, 2),
        "seal_zmin_mm": round(zmin_mm, 3),
        "seal_halfwidth_mm": round(ymax_mm, 2),
        "max_penetration_um": round(max_pen_um, 1),
        "max_penetration_static_um": round(max_pen_static_um, 1),
        "max_penetration_pusher_um": round(max_pen_pusher_um, 1),
        "peak_contact_force_n": round(peak_f, 1),
        "peak_actuator_force_n": round(peak_act, 1),
        "max_flexvert_lambda": round(max_lam, 3),
        "max_active_contact_vertices": int(max_lam_nz),
        "ms_per_step": round(wall / n * 1e3, 2),
        "wall_s": round(wall, 2),
    }
    if record_trace:
        out["trace"] = trace
    return out


def main():
    rows = []
    for ipc in (False, True):
        r = run(ipc=ipc, record_trace=True)
        rows.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}, ensure_ascii=False), flush=True)
    dest = os.path.join(HERE, "..", "..", "results", "soft_seal_insert_v0.json")
    with open(dest, "w") as f:
        json.dump({"task": "soft_seal_insert v0: flexible 2D-flex seal pressed into a U channel",
                   "note": "grid 12x4 flex, 1 mm thick, channel 10 mm wide, pusher 14 mm press in 0.5 s, hold 0.3 s; dt 2 ms",
                   "rows": rows}, f, indent=1)
    print("saved", os.path.abspath(dest))


if __name__ == "__main__":
    main()
