"""Newton VBD stress scene for the d_hat barrier: a heavy sphere is fired at a pinned cloth grid.

Mirrors newton/tests/test_solver_vbd.py::_build_sphere_drop_on_cloth (the only working
cloth <-> rigid VBD contact recipe in the tree):
  - 16x16 cloth, cell 1/16 m, all four edges pinned (fix_* = True), particle_radius 5 mm
  - rigid sphere r = 0.25 m, mass 20 kg, initial speed 8 m/s down, starts 0.4 m above the cloth
  - solver gets the CollisionPipeline and does its own collision each step
Metrics (geometric, solver independent):
  worst_pen = max over frames of max(0, R - |p - c|)
  body_z_final = sphere centre height at the end (tunnelling shows as z << 0)
Usage:
  python newton_dhat_cloth_sphere.py --dat --dhat 0 --frames 60 --out /tmp/x.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import warp as wp

import newton

HERE = os.path.dirname(os.path.abspath(__file__))
R_SPHERE = 0.25


def build(ke, radius, mass=20.0):
    builder = newton.ModelBuilder()  # Z up, gravity -Z
    builder.add_cloth_grid(
        pos=wp.vec3(-0.5, -0.5, 0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=16,
        dim_y=16,
        cell_x=1.0 / 16.0,
        cell_y=1.0 / 16.0,
        mass=0.05,
        fix_left=True,
        fix_right=True,
        fix_top=True,
        fix_bottom=True,
        tri_ke=1.0e3,
        tri_ka=1.0e3,
        tri_kd=1.0e-1,
        edge_ke=1.0e-2,
        particle_radius=radius,
    )
    inertia_val = 0.4 * mass * 0.25**2
    inertia = wp.mat33(inertia_val, 0.0, 0.0, 0.0, inertia_val, 0.0, 0.0, 0.0, inertia_val)
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.4), wp.quat_identity()),
        mass=mass,
        inertia=inertia,
        lock_inertia=True,
    )
    builder.add_shape_sphere(body=body, radius=R_SPHERE)
    builder.color()
    model = builder.finalize()
    model.soft_contact_ke = ke
    model.soft_contact_kd = 1.0e-5
    model.soft_contact_mu = 0.5
    return model, body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dhat", type=float, default=0.0)
    ap.add_argument("--dat", action="store_true")
    ap.add_argument("--ke", type=float, default=1.0e4)
    ap.add_argument("--radius", type=float, default=5.0e-3)
    ap.add_argument("--drop", type=float, default=8.0)
    ap.add_argument("--mass", type=float, default=20.0)
    ap.add_argument("--dt", type=float, default=1.0/60.0)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    model, body = build(args.ke, args.radius, args.mass)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.1)
    solver = newton.solvers.SolverVBD(
        model,
        iterations=4,
        rigid_soft_enable_dat=args.dat,
        rigid_body_particle_contact_buffer_size=1024,
        collision_pipeline=pipeline,
        rigid_soft_contact_barrier_dhat=args.dhat,
    )
    state_in, state_out = model.state(), model.state()
    qd = state_in.body_qd.numpy()
    qd[body][:3] = [0.0, 0.0, -args.drop]
    state_in.body_qd.assign(qd)

    worst_pen = 0.0
    worst_pen_frame = -1
    body_z = 0.0
    nan = False
    t0 = time.time()
    for frame in range(args.frames):
        solver.step(state_in, state_out, None, None, args.dt)
        state_in, state_out = state_out, state_in
        q = state_in.particle_q.numpy()
        bq = state_in.body_q.numpy()[body]
        if not (np.isfinite(q).all() and np.isfinite(bq).all()):
            nan = True
            break
        gap = np.linalg.norm(q - bq[None, :3], axis=1) - R_SPHERE
        pen = max(0.0, -float(gap.min()))
        if pen > worst_pen:
            worst_pen = pen
            worst_pen_frame = frame
        body_z = float(bq[2])
    wall = time.time() - t0
    out = {
        "dhat": args.dhat, "dat": bool(args.dat), "ke": args.ke, "radius": args.radius,
        "drop_m_s": args.drop, "mass": args.mass, "dt": args.dt, "frames": args.frames,
        "nan": nan,
        "worst_penetration_um": round(worst_pen * 1e6, 3),
        "worst_penetration_frame": worst_pen_frame,
        "body_z_final_m": round(body_z, 5),
        "caught": bool(body_z > -0.5),
        "wall_s": round(wall, 2),
        "ms_per_frame": round(wall / args.frames * 1e3, 2),
    }
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
