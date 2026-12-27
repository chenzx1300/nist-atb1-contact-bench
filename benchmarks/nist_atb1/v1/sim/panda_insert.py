"""Franka Panda + 4 mm peg entering a 72-gon clearance hole in MuJoCo.

Scripted Cartesian insertion (IK + position servos) so that the only thing that
changes between runs is the solver / contact model. Used for the V0-V2 videos and
for the solver-layer comparison in the NIST ATB1 evaluation plan.
"""
import argparse
import json
import math
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

SCENE = os.path.join(os.path.dirname(__file__), "scene_panda_peg.xml")
PLATE_TOP = 0.5015
CX = 0.5545
PEG_HALF_L = 0.005
HAND_HOME = np.array([CX, 0.0, 0.6245])
GAINS = np.array([4500.0, 4500.0, 3500.0, 3500.0, 2000.0, 2000.0, 2000.0])



R_PEG = 0.002
R_HOLE = 0.002052
N_SEG = 72
PLATE_BOT = PLATE_TOP - 0.004
BARRIER_DHAT = 0.0002
BARRIER_KAPPA = 20.0
W_WALL = 2 * math.pi * R_HOLE / N_SEG * 1.15


def barrier_force(model, data, gid, dhat=BARRIER_DHAT, kappa=BARRIER_KAPPA, fcap=300.0):
    """3D barrier prototype (R3): peg axis segment vs the 72 wall boxes.

    Explicit force, barrier potential b = -kappa (dhat-g)^2 ln(g/dhat) on the
    gap g between the peg cylinder and the closest wall point. Returns (F, pen, |F|).
    """
    c = data.geom_xpos[gid]
    ax = data.geom_xmat[gid].reshape(3, 3)[:, 2]
    bottom = c + PEG_HALF_L * ax
    top = c - PEG_HALF_L * ax
    if bottom[2] > PLATE_TOP + 0.002 or top[2] < PLATE_BOT:
        return np.zeros(3), 0.0, 0.0

    T, H, W = 0.0003, 0.004, W_WALL
    Rc = R_HOLE + T / 2
    zc = PLATE_TOP - H / 2
    pts = [bottom + (top - bottom) * (k / 4.0) for k in range(5)]

    F = np.zeros(3)
    pen = 0.0
    for i in range(N_SEG):
        th = 2 * math.pi * i / N_SEG
        cth, sth = math.cos(th), math.sin(th)
        xc, yc = CX + Rc * cth, Rc * sth
        for p in pts:
            dx, dy, dz = p[0] - xc, p[1] - yc, p[2] - zc
            lx = dx * cth + dy * sth
            ly = -dx * sth + dy * cth
            qx = max(-T / 2, min(T / 2, lx))
            qy = max(-W / 2, min(W / 2, ly))
            qz = max(-H / 2, min(H / 2, dz))
            ddx, ddy, ddz = lx - qx, ly - qy, dz - qz
            dist = math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
            if dist < 1e-12:
                # axis point inside the wall: push up and inward
                nx, ny, nz = -cth, -sth, 1.0
                nrm = math.sqrt(nx * nx + ny * ny + nz * nz)
                nx, ny, nz = nx / nrm, ny / nrm, nz / nrm
                gap = -R_PEG
            else:
                nx_l, ny_l, nz_l = ddx / dist, ddy / dist, ddz / dist
                nx = nx_l * cth - ny_l * sth
                ny = nx_l * sth + ny_l * cth
                nz = nz_l
                gap = dist - R_PEG
            if gap < dhat:
                gg = max(gap, 1e-8)
                u = max(0.0, dhat - gg)
                mag = kappa * (2 * u * math.log(dhat / gg) + u * u / gg)
                mag = min(mag, fcap)
                F += mag * np.array([nx, ny, nz])
                pen = max(pen, max(0.0, -gap))
    return F, pen, float(np.linalg.norm(F))


PEG_COMPLIANT_BLOCK = (
    '<joint name="peg_cx" type="slide" axis="1 0 0" range="-0.002 0.002" stiffness="{kx}" damping="{cx}" armature="0.005" frictionloss="0"/>\n'
    '                      <joint name="peg_cy" type="slide" axis="0 1 0" range="-0.002 0.002" stiffness="{kx}" damping="{cx}" armature="0.005" frictionloss="0"/>\n'
    '                      <joint name="peg_rx" type="hinge" axis="1 0 0" range="-0.035 0.035" stiffness="{kt}" damping="{ct}" armature="0.0001" frictionloss="0"/>\n'
    '                      <joint name="peg_ry" type="hinge" axis="0 1 0" range="-0.035 0.035" stiffness="{kt}" damping="{ct}" armature="0.0001" frictionloss="0"/>\n' 
)


def load_model(compliant=None, scene=SCENE):
    """MuJoCo model. compliant = dict(kx, kth) adds a 4-DOF spring holder on the peg.

    The holder is two slides (x, y; N/m) and two hinges (rx, ry; N m/rad) between the
    hand and the peg body, with ~0.3 damping ratio. It stands in for an RCC-style
    passive compliant wrist used in assembly.
    """
    if not compliant:
        return mujoco.MjModel.from_xml_path(scene)
    kx = float(compliant.get("kx", 200.0))
    kt = float(compliant.get("kth", 20.0))
    m_peg = 0.001
    cx = 2 * 0.3 * math.sqrt(kx * m_peg)
    ct = 2 * 0.3 * math.sqrt(kt * 1e-7)
    block = PEG_COMPLIANT_BLOCK.format(kx=kx, cx=cx, kt=kt, ct=ct)
    xml = open(scene).read()
    key = '<body name="peg" pos="0 0 0.103">'
    if key not in xml:
        raise RuntimeError("peg body not found in scene")
    xml = xml.replace(key, key + "\n                      " + block, 1)
    tmp = os.path.join(os.path.dirname(scene), "_scene_peg_compliant.xml")
    with open(tmp, "w") as f:
        f.write(xml)
    try:
        return mujoco.MjModel.from_xml_path(tmp)
    finally:
        os.remove(tmp)


def _tip(m, d, gid):
    return d.geom_xpos[gid] + PEG_HALF_L * d.geom_xmat[gid].reshape(3, 3)[:, 2]


def ik(m, d, target_p, R_des, q_init, iters=40):
    q = q_init.copy()
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))
    lo, hi = m.jnt_range[:7, 0], m.jnt_range[:7, 1]
    for _ in range(iters):
        d.qpos[:7] = q
        mujoco.mj_forward(m, d)
        p = d.xpos[9]
        R = d.xmat[9].reshape(3, 3)
        ep = target_p - p
        RdR = R_des @ R.T
        ang = np.arccos(np.clip((np.trace(RdR) - 1) / 2, -1, 1))
        if ang < 1e-8:
            er = np.zeros(3)
        else:
            er = ang / (2 * np.sin(ang)) * np.array(
                [RdR[2, 1] - RdR[1, 2], RdR[0, 2] - RdR[2, 0], RdR[1, 0] - RdR[0, 1]]
            )
        e = np.concatenate([ep, er])
        if np.linalg.norm(e) < 1e-7:
            break
        mujoco.mj_jacBody(m, d, jp, jr, 9)
        J = np.vstack([jp, jr])[:, :7]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        q = np.clip(q + 0.6 * dq, lo, hi)
    return q


def run(solver="pgs", offset_mm=0.10, speed_mm_s=5.0, depth_mm=13.0, dt=0.0005, render=False, video_out=None, contact="soft",
        tilt_deg=0.0, compliant=None):
    model = load_model(compliant)
    model.opt.timestep = dt
    model.opt.solver = {"pgs": mujoco.mjtSolver.mjSOL_PGS, "cg": mujoco.mjtSolver.mjSOL_CG, "newton": mujoco.mjtSolver.mjSOL_NEWTON}[solver]
    model.opt.iterations = 100
    model.opt.ls_iterations = 50
    model.opt.tolerance = 1e-8

    # robot links are driven kinematically by IK; disable their contacts to
    # keep the contact set limited to peg-vs-walls (the object of study)
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
        if 1 <= b <= 12 and bname != "peg":
            model.geom_contype[g] = 0
            model.geom_conaffinity[g] = 0
    gid0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "peg_geom")
    model.geom_matid[gid0] = -1
    model.geom_rgba[gid0] = [0.95, 0.45, 0.10, 1.0]
    for g in range(model.ngeom):
        bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
        if bn.startswith("wall"):
            model.geom_matid[g] = -1
            model.geom_rgba[g] = [0.55, 0.63, 0.74, 1.0]
    if contact == "barrier":
        # R3 fallback: peg-wall MuJoCo contacts off, barrier force applied externally
        model.geom_contype[gid0] = 0
        model.geom_conaffinity[gid0] = 0
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.ctrl[7] = 0.0  # fingers closed (visual only; peg is rigidly attached)
    home_q = data.qpos[:7].copy()
    for _ in range(max(400, int(0.4 / dt))):  # settle for 0.4 s of sim time, whatever dt is
        data.ctrl[:7] = home_q + data.qfrc_bias[:7] / GAINS
        mujoco.mj_step(model, data)

    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "peg_geom")
    hid = 9
    p0 = data.xpos[hid].copy()
    R0 = data.xmat[hid].reshape(3, 3).copy()
    tip0 = _tip(model, data, gid)
    th = math.radians(tilt_deg)
    ct_, st_ = math.cos(th), math.sin(th)
    R_tilt = np.array([[ct_, 0.0, st_], [0.0, 1.0, 0.0], [-st_, 0.0, ct_]])  # world-y tilt, in the offset plane
    R_des = R_tilt @ R0
    d_ik = mujoco.MjData(model)
    q_target = data.qpos[:7].copy()
    hand_t = p0.copy()

    speed = speed_mm_s * 1e-3
    depth = depth_mm * 1e-3
    offset = offset_mm * 1e-3
    t_move = depth / speed
    n_steps = int((0.1 + t_move + 0.2) / dt)

    max_pen_um = 0.0
    max_force = 0.0
    max_track_err = 0.0
    jitter = []
    last_bottom = None
    frames = []
    trace = []

    os.environ.setdefault("MUJOCO_GL", "egl")
    renderer = None
    frame_dir = None
    if render:
        from PIL import Image, ImageDraw, ImageFont
        import mujoco as mj
        _base = "V3 barrier" if contact == "barrier" else {"pgs": "V0 PGS soft", "cg": "V1 CG soft", "newton": "V2 Newton soft"}[solver]
        label = f"{_base} · {'compliant' if compliant else 'rigid'} grip"
        if tilt_deg:
            label += f" · tilt {tilt_deg:g}deg"
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
        if video_out:
            frame_dir = os.path.join(os.path.dirname(video_out), "_frames_" + os.path.splitext(os.path.basename(video_out))[0])
            os.makedirs(frame_dir, exist_ok=True)
            for f in os.listdir(frame_dir):
                os.remove(os.path.join(frame_dir, f))
        renderer = mj.Renderer(model, 360, 640)
        cam = mj.MjvCamera()
        cam.lookat[:] = [CX, 0.0, 0.553]
        cam.distance = 0.050
        cam.azimuth = 90
        cam.elevation = -8
        close_r = mj.Renderer(model, 360, 320)
        wide_r = mj.Renderer(model, 360, 320)
        close_cam = mj.MjvCamera()
        close_cam.lookat[:] = [CX, 0.0, 0.5025]
        close_cam.distance = 0.032
        close_cam.azimuth = 90
        close_cam.elevation = -12
        wide_cam = mj.MjvCamera()
        wide_cam.lookat[:] = [0.45, 0.0, 0.455]
        wide_cam.distance = 0.55
        wide_cam.azimuth = 90
        wide_cam.elevation = -5
        opt_close = mj.MjvOption()
        opt_close.geomgroup[2] = 0
        opt_close.geomgroup[3] = 0
        opt_wide = mj.MjvOption()
        model.vis.map.znear = 0.001
        model.vis.map.zfar = 2.0

    for k in range(n_steps):
        t = k * dt
        conv = min(depth, speed * max(0.0, t - 0.1))
        target_tip = np.array([tip0[0] + offset, tip0[1], tip0[2] - conv])
        if k % 10 == 0:
            # drive the peg TIP (not the hand) to target_tip, so a tilt offset does
            # not silently shift the tip away from the hole axis
            hand_t = target_tip + (p0 - tip0)
            for _ in range(2):
                q_target = ik(model, d_ik, hand_t, R_des, q_target, iters=30)
                d_ik.qpos[:7] = q_target
                mujoco.mj_forward(model, d_ik)
                e = target_tip - _tip(model, d_ik, gid)
                if np.linalg.norm(e) < 2e-7:
                    break
                hand_t = hand_t + e
        data.ctrl[:7] = q_target + data.qfrc_bias[:7] / GAINS

        bf = np.zeros(3)
        bpen = 0.0
        bmag = 0.0
        if contact == "barrier":
            bf, bpen, bmag = barrier_force(model, data, gid)
            peg_body = model.geom_bodyid[gid]
            data.xfrc_applied[peg_body, :3] = bf
            data.xfrc_applied[peg_body, 3:] = 0.0

        mujoco.mj_step(model, data)

        bottom = data.geom_xpos[gid] + PEG_HALF_L * data.geom_xmat[gid].reshape(3, 3)[:, 2]
        depth_now = max(0.0, PLATE_TOP - bottom[2])
        if last_bottom is not None:
            v = (bottom[2] - last_bottom) / dt
            jitter.append(v)
        last_bottom = bottom[2].copy()

        force_now = 0.0
        pen_now = 0.0
        if contact == "barrier":
            force_now = bmag
            pen_now = bpen * 1e6
            max_pen_um = max(max_pen_um, pen_now)
            max_force = max(max_force, bmag)
        for i in range(data.ncon):
            c = data.contact[i]
            if gid not in (c.geom1, c.geom2):
                continue
            pen_now = max(pen_now, -c.dist * 1e6)
            max_pen_um = max(max_pen_um, -c.dist * 1e6)
            arr = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, arr)
            force_now += abs(arr[0])
            max_force = max(max_force, abs(arr[0]))
        if k % 50 == 0:
            trace.append([round(t, 4), round(float(bottom[2]), 6), round(force_now, 4), round(pen_now, 2)])

        max_track_err = max(max_track_err, np.linalg.norm(data.xpos[hid] - hand_t))

        if renderer is not None and k % int(round(1 / 30 / dt)) == 0:
            if frame_dir:
                close_r.update_scene(data, camera=close_cam, scene_option=opt_close)
                wide_r.update_scene(data, camera=wide_cam, scene_option=opt_wide)
                ci = Image.fromarray(close_r.render())
                wi = Image.fromarray(wide_r.render())
                img = Image.new("RGB", (640, 360))
                img.paste(ci, (0, 0))
                img.paste(wi, (320, 0))
            else:
                renderer.update_scene(data, camera=cam)
                img = Image.fromarray(renderer.render())
            if frame_dir:
                d = ImageDraw.Draw(img, "RGBA")
                d.rectangle([6, 6, 286, 74], fill=(15, 23, 42, 205))
                d.text((12, 10), label, font=font, fill=(255, 255, 255))
                d.text((12, 30), f"4 mm peg . offset {offset_mm:.2f} mm . {speed_mm_s:.0f} mm/s", font=font_s, fill=(203, 213, 225))
                d.text((12, 46), f"t = {t:4.2f} s   depth = {depth_now*1e3:5.2f} mm", font=font_s, fill=(203, 213, 225))
                d.text((12, 60), f"F = {force_now:5.2f} N   pen = {pen_now:5.1f} um", font=font_s, fill=(252, 165, 165))
                img.save(os.path.join(frame_dir, f"{len(frames):04d}.png"))
            frames.append(np.asarray(img))

    if renderer is not None:
        renderer.close()
        if renderer is not None and frame_dir:
            close_r.close(); wide_r.close()
        if frame_dir and video_out:
            import shutil, subprocess
            ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
            os.makedirs(os.path.dirname(video_out), exist_ok=True)
            subprocess.run([ffmpeg, "-y", "-framerate", "30", "-i", os.path.join(frame_dir, "%04d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", video_out],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    bottom = data.geom_xpos[gid] + PEG_HALF_L * data.geom_xmat[gid].reshape(3, 3)[:, 2]
    final_depth = max(0.0, PLATE_TOP - bottom[2]) * 1e3
    res = {
        "solver": solver,
        "contact": contact,
        "offset_mm": offset_mm,
        "speed_mm_s": speed_mm_s,
        "dt": dt,
        "final_depth_mm": final_depth,
        "max_penetration_um": max_pen_um,
        "max_contact_force_n": max_force,
        "max_track_err_um": max_track_err * 1e6,
        "strict_success": bool(final_depth >= 2.5),
        "tilt_deg": tilt_deg,
        "compliant": compliant,
        "peg_tip_x_mm": round(float(tip0[0]) * 1e3, 4),
        "n_frames": len(frames),
        "trace": trace,
    }
    return res, frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", default="pgs", choices=["pgs", "cg", "newton"])
    ap.add_argument("--contact", default="soft", choices=["soft", "barrier"])
    ap.add_argument("--offset", type=float, default=0.10)
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--depth", type=float, default=13.0)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--video-out", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--tilt", type=float, default=0.0)
    ap.add_argument("--compliant", action="store_true")
    ap.add_argument("--kx", type=float, default=200.0)
    ap.add_argument("--kth", type=float, default=20.0)
    args = ap.parse_args()
    comp = {"kx": args.kx, "kth": args.kth} if args.compliant else None
    res, frames = run(args.solver, args.offset, args.speed, args.depth, render=args.render, video_out=args.video_out or None, contact=args.contact, tilt_deg=args.tilt, compliant=comp)
    print(json.dumps(res, ensure_ascii=False))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
