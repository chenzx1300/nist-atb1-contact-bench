"""L2: Franka picks a free 4 mm peg from a tray and inserts it into the hole.

Tier distinction:
  L1 (panda_insert.py): peg rigidly fixed to the hand; isolates insertion contact.
  L2 (this file): pegs are free bodies held by finger friction; grasp, lift and
      transport are part of the episode. Grasp success and slip are reported.

Usage:
  python panda_l2.py --contact soft|barrier [--render --video-out ...]
"""
import argparse
import json
import math
import os
import re

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

import panda_insert as P

BASE_SCENE = os.path.join(os.path.dirname(__file__), "scene_panda_peg.xml")
L2_SCENE = os.path.join(os.path.dirname(__file__), "scene_panda_l2.xml")
CX = P.CX
PICK_X = CX + 0.080
PLATE_TOP = P.PLATE_TOP
PEG_HALF_L = P.PEG_HALF_L
GAINS = P.GAINS
HAND_DROP = 0.1029          # fingertip pad z relative to hand body origin
TRAY_DEPTH = 0.002


def build_scene():
    s = open(BASE_SCENE).read()
    s = re.sub(r'\s*<body name="peg".*?</body>', "", s, flags=re.S)
    s = s.replace('pos="0.5545 0 0.496" rgba="0.12 0.12 0.14 1" contype="1" conaffinity="1"',
                  'name="insert_stand" pos="0.5545 0 0.496" rgba="0.12 0.12 0.14 1" contype="2" conaffinity="4"')
    # tray: 72-gon ring at PICK_X, top = PLATE_TOP, depth 2 mm
    R_HOLE = P.R_HOLE
    n = P.N_SEG
    t, h = 0.0003, TRAY_DEPTH
    w = 2 * math.pi * R_HOLE / n * 1.15
    rc = R_HOLE + t / 2
    tray = []
    for i in range(n):
        th = 2 * math.pi * i / n
        x, y = PICK_X + rc * math.cos(th), rc * math.sin(th)
        tray.append(
            f'<body name="tray{i}" pos="{x:.9f} {y:.9f} {PLATE_TOP - h/2:.9f}" euler="0 0 {th:.9f}">'
            f'<geom type="box" size="{t/2:.9f} {w/2:.9f} {h/2:.9f}" friction="0.5 0.005 0.0001" '
            f'solref="0.005 1" solimp="0.9 0.95 0.001" contype="2" conaffinity="4" rgba="0.35 0.42 0.5 1"/>'
            f'</body>'
        )
    add = '\n'.join(tray) + f'''
    <geom name="tray_base" type="box" size="0.008 0.008 0.0005" pos="{PICK_X} 0 {PLATE_TOP - TRAY_DEPTH - 0.0005:.6f}"
          rgba="0.16 0.18 0.2 1" contype="2" conaffinity="4"/>
    <body name="peg_free" pos="{PICK_X} 0 {PLATE_TOP - TRAY_DEPTH + PEG_HALF_L:.9f}">
      <freejoint name="peg_joint"/>
      <geom name="peg_geom" type="cylinder" size="{P.R_PEG} {PEG_HALF_L}" density="7800"
            friction="0.8 0.01 0.001" solref="0.005 1" solimp="0.9 0.95 0.001"
            contype="4" conaffinity="7" rgba="0.95 0.45 0.10 1"/>
    </body>
'''
    s = s.replace("  </worldbody>", add + "  </worldbody>", 1)
    open(L2_SCENE, "w").write(s)
    return L2_SCENE


def setup(model, contact="soft"):
    # collision bits: fingers<->peg, peg<->insert walls/tray/base
    for g in range(model.ngeom):
        bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if gn in ("insert_stand", "tray_base"):
            model.geom_contype[g], model.geom_conaffinity[g] = 2, 4
        elif bn in ("left_finger", "right_finger"):
            model.geom_contype[g], model.geom_conaffinity[g] = 1, 4
        elif bn == "peg_free":
            model.geom_contype[g], model.geom_conaffinity[g] = 4, 7
        elif bn.startswith("wall") or bn.startswith("tray") or bn in ("insert_stand",):
            if contact == "barrier" and bn.startswith("wall"):
                model.geom_contype[g], model.geom_conaffinity[g] = 0, 0
            else:
                model.geom_contype[g], model.geom_conaffinity[g] = 2, 4
        else:
            model.geom_contype[g], model.geom_conaffinity[g] = 0, 0
        # colours
        if bn == "peg_free":
            model.geom_matid[g] = -1
            model.geom_rgba[g] = [0.95, 0.45, 0.10, 1.0]
        if bn.startswith("wall"):
            model.geom_matid[g] = -1
            model.geom_rgba[g] = [0.55, 0.63, 0.74, 1.0]


def run(contact="soft", offset_mm=0.0, grip_force=10.0, grasp_dx_mm=0.0, grasp_dz_mm=0.0, render=False, video_out=None, dt=0.0005):
    build_scene()
    model = mujoco.MjModel.from_xml_path(L2_SCENE)
    model.opt.timestep = dt
    model.opt.iterations = 100
    model.opt.ls_iterations = 50
    model.opt.tolerance = 1e-8
    setup(model, contact)
    # force-controlled grip on the finger tendon: force = ctrl (N); negative closes
    model.actuator_gainprm[7, 0] = 1.0
    model.actuator_biasprm[7, 1:] = 0.0
    model.actuator_ctrlrange[7] = [-60.0, 60.0]
    model.actuator_forcerange[7] = [-60.0, 60.0]

    data = mujoco.MjData(model)
    data.qpos[:] = 0
    home = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
    data.qpos[:7] = home
    data.qpos[7:9] = [0.04, 0.04]
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "peg_joint")
    qa = model.jnt_qposadr[jid]
    data.qpos[qa:qa+3] = [PICK_X, 0.0, PLATE_TOP - TRAY_DEPTH + PEG_HALF_L]
    data.qpos[qa+3:qa+7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    data.ctrl[7] = 255.0

    # settle the peg in the tray and the arm at home
    for _ in range(600):
        data.ctrl[:7] = home + data.qfrc_bias[:7] / GAINS
        mujoco.mj_step(model, data)

    hid = 9
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "peg_geom")
    pbid = model.geom_bodyid[gid]
    p0 = data.xpos[hid].copy()
    R0 = data.xmat[hid].reshape(3, 3).copy()
    peg0 = data.xpos[pbid].copy()
    d_ik = mujoco.MjData(model)
    q_target = data.qpos[:7].copy()

    # waypoints: (duration, x, y, z, fingers_closed)
    z_grasp = peg0[2] - PEG_HALF_L + PEG_HALF_L - HAND_DROP + 0.0025  # pads near peg top
    # pads at hand_z - HAND_DROP; want pads at peg_top - 2.5 mm
    z_grasp = (peg0[2] + PEG_HALF_L - 0.0025) + HAND_DROP
    gx = PICK_X + grasp_dx_mm * 1e-3
    gz = z_grasp + grasp_dz_mm * 1e-3
    plan = [
        (1.0, gx, 0.0, 0.635, False),              # move above tray
        (0.6, gx, 0.0, gz, False),                 # descend to grasp height
        (0.4, gx, 0.0, gz, True),                  # close fingers
        (0.8, PICK_X, 0.0, 0.680, True),           # lift
        (1.5, CX + offset_mm * 1e-3, 0.0, 0.680, True),   # transport above insert hole
        (1.0, CX + offset_mm * 1e-3, 0.0, 0.6242, True),  # descend to pre-insert
        (2.6, CX + offset_mm * 1e-3, 0.0, 0.6112, True),  # insert 13 mm
    ]

    total = sum(p[0] for p in plan)
    n_steps = int((total + 0.2) / dt)

    # rendering
    renderer = None
    if render:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        close_r = mujoco.Renderer(model, 360, 320)
        wide_r = mujoco.Renderer(model, 360, 320)
        close_cam = mujoco.MjvCamera()
        wide_cam = mujoco.MjvCamera()
        wide_cam.lookat[:] = [0.5945, 0.0, 0.50]
        wide_cam.distance = 0.45
        wide_cam.azimuth = 90
        wide_cam.elevation = -5
        model.vis.map.znear = 0.001
        model.vis.map.zfar = 2.0
        frame_dir = None
        if video_out:
            frame_dir = os.path.join(os.path.dirname(video_out), "_frames_l2_" + contact)
            os.makedirs(frame_dir, exist_ok=True)
            for f in os.listdir(frame_dir):
                os.remove(os.path.join(frame_dir, f))

    # phase schedule
    segs = []
    t0 = 0.0
    for dur, x, y, z, closed in plan:
        segs.append((t0, t0 + dur, np.array([x, y, z]), closed))
        t0 += dur

    # start pose for interpolation
    cur = p0.copy()
    grasp_ref = None
    lift_ref = None
    peg_z_lift = None
    max_pen_um = 0.0
    max_force = 0.0
    max_grasp_force = 0.0
    slip_mm = 0.0
    max_hole_pen_um = 0.0
    max_hole_force = 0.0
    max_other_pen_um = 0.0
    max_other_force = 0.0
    slip_transport_mm = 0.0
    slip_insert_mm = 0.0
    grasp_ok = False
    frames = []
    trace = []
    dbg = []

    for k in range(n_steps):
        t = k * dt
        seg = None
        for s0, s1, target, closed in segs:
            if s0 <= t < s1:
                seg = (s0, s1, target, closed)
                break
        if seg is None:
            s0, s1, target, closed = segs[-1]
            tgt = target
            fingers_closed = closed
        else:
            s0, s1, target, closed = seg
            frac = min(1.0, (t - s0) / max(1e-9, s1 - s0))
            # start of this segment = previous target (or p0)
            prev = p0.copy()
            for j, (a0, a1, tg, cl) in enumerate(segs):
                if a1 <= s0 + 1e-12:
                    prev = tg
            tgt = prev + frac * (target - prev)
            fingers_closed = closed

        if k % 5 == 0:
            q_target = P.ik(model, d_ik, tgt, R0, q_target)
        data.ctrl[:7] = q_target + data.qfrc_bias[:7] / GAINS
        data.ctrl[7] = -grip_force if fingers_closed else 40.0

        bf = np.zeros(3)
        if contact == "barrier":
            bf, _, _ = P.barrier_force(model, data, gid)
            data.xfrc_applied[pbid, :3] = bf
            data.xfrc_applied[pbid, 3:] = 0.0
        mujoco.mj_step(model, data)

        # measure peg-finger contacts and peg-wall contacts
        for i in range(data.ncon):
            c = data.contact[i]
            if gid not in (c.geom1, c.geom2):
                continue
            arr = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, arr)
            f = abs(arr[0])
            other = model.geom_bodyid[c.geom2 if c.geom1 == gid else c.geom1]
            oname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, other) or ""
            if oname in ("left_finger", "right_finger"):
                max_grasp_force = max(max_grasp_force, f)
            elif oname.startswith("wall"):
                max_force = max(max_force, f)
                max_pen_um = max(max_pen_um, max(0.0, -c.dist) * 1e6)
                max_hole_force = max(max_hole_force, f)
                max_hole_pen_um = max(max_hole_pen_um, max(0.0, -c.dist) * 1e6)
            else:
                max_other_force = max(max_other_force, f)
                max_other_pen_um = max(max_other_pen_um, max(0.0, -c.dist) * 1e6)

        # peg vs hand relative pose (slip)
        rel = data.xpos[pbid] - data.xpos[hid]
        if t < 2.0:
            grasp_ref = rel.copy()
        if t >= 2.0 and grasp_ref is not None:
            ds = float(np.linalg.norm(rel - grasp_ref) * 1e3)
            slip_mm = max(slip_mm, ds)
            if t < 4.3:
                slip_transport_mm = max(slip_transport_mm, ds)
            else:
                slip_insert_mm = max(slip_insert_mm, ds)
        if peg_z_lift is None and t >= 2.9:
            peg_z_lift = float(data.xpos[pbid][2])

        if k % 200 == 0:
            dbg.append([round(t, 2), round(float(data.xpos[pbid][2]) * 1e3, 1), round(float(data.xpos[hid][2]) * 1e3, 1), round(float(data.qpos[7]), 4), round(max_grasp_force, 2)])
        if render and k % int(round(1 / 10 / dt)) == 0:
            close_cam.lookat[:] = data.xpos[pbid] - np.array([0, 0, 0.015])
            close_cam.distance = 0.16
            close_cam.azimuth = 90
            close_cam.elevation = -10
            close_r.update_scene(data, camera=close_cam)
            wide_r.update_scene(data, camera=wide_cam)
            ci = Image.fromarray(close_r.render())
            wi = Image.fromarray(wide_r.render())
            img = Image.new("RGB", (640, 360))
            img.paste(ci, (0, 0))
            img.paste(wi, (320, 0))
            if frame_dir:
                d = ImageDraw.Draw(img, "RGBA")
                d.rectangle([6, 6, 300, 74], fill=(15, 23, 42, 205))
                d.text((12, 10), ("L2 pick-grasp-insert  " + contact), font=font, fill=(255, 255, 255))
                d.text((12, 30), f"t = {t:4.2f} s   phase = {'grasp' if fingers_closed else 'approach'}", font=font_s, fill=(203, 213, 225))
                d.text((12, 46), f"peg z = {data.xpos[pbid][2]*1e3:6.1f} mm   F_grasp = {max_grasp_force:4.1f} N", font=font_s, fill=(203, 213, 225))
                d.text((12, 60), f"slip = {slip_mm:4.2f} mm   pen = {max_pen_um:4.1f} um", font=font_s, fill=(252, 165, 165))
                img.save(os.path.join(frame_dir, f"{len(frames):04d}.png"))
            frames.append(np.asarray(img))

    if render:
        close_r.close(); wide_r.close()
        if frame_dir and video_out:
            import shutil, subprocess
            ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
            os.makedirs(os.path.dirname(video_out), exist_ok=True)
            subprocess.run([ffmpeg, "-y", "-framerate", "10", "-i", os.path.join(frame_dir, "%04d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", video_out],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # final insertion depth relative to insert plate top
    ax = data.geom_xmat[gid].reshape(3, 3)[:, 2]
    bottom = data.geom_xpos[gid] - PEG_HALF_L * abs(ax[2])
    depth = max(0.0, PLATE_TOP - bottom[2]) * 1e3
    rel_end = data.xpos[pbid] - data.xpos[hid]
    slip_final = float(np.linalg.norm(rel_end - grasp_ref) * 1e3) if grasp_ref is not None else 0.0
    grasp_ok = slip_final < 8.0 and peg_z_lift is not None and peg_z_lift > PLATE_TOP + 0.03
    res = {
        "contact": contact, "dt": dt,
        "final_peg_z_mm": float(data.xpos[pbid][2] * 1e3),
        "insert_depth_mm": float(depth),
        "grasp_ok": bool(grasp_ok),
        "slip_mm": float(slip_mm),
        "slip_final_mm": slip_final,
        "max_grasp_force_n": float(max_grasp_force),
        "max_insert_force_n": float(max_force),
        "max_penetration_um": float(max_pen_um),
        "max_hole_pen_um": float(max_hole_pen_um),
        "max_hole_force_n": float(max_hole_force),
        "max_other_pen_um": float(max_other_pen_um),
        "max_other_force_n": float(max_other_force),
        "slip_transport_mm": float(slip_transport_mm),
        "slip_insert_mm": float(slip_insert_mm),
        "strict_success": bool(grasp_ok and depth >= 2.5),
        "n_frames": len(frames),
        "dbg": dbg,
    }
    return res, frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--contact", default="soft", choices=["soft", "barrier"])
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--grip-force", type=float, default=10.0)
    ap.add_argument("--grasp-dx", type=float, default=0.0)
    ap.add_argument("--grasp-dz", type=float, default=0.0)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--video-out", default="")
    args = ap.parse_args()
    res, _ = run(args.contact, args.offset, args.grip_force, args.grasp_dx, args.grasp_dz, args.render, args.video_out or None)
    print(json.dumps(res))
