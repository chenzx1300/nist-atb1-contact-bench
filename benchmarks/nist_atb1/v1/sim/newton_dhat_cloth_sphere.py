"""Minimal Newton VBD scene for the d_hat barrier test: a cloth sheet falls onto a rigid sphere.

The cloth is a 16x16 grid (80 mm x 80 mm, cell 5 mm), free (no pinned vertices), starting 40 mm
above the top of a 20 mm-radius static sphere.  Contacts are cloth particle <-> sphere only.
Penetration is measured geometrically at the end of the run:
    pen_i = max(0, particle_radius + R_sphere - |p_i - c|)
Usage:
  .venv/bin/python newton_dhat_cloth_sphere.py --dhat 0.0001 --frames 120
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverVBD

HERE = os.path.dirname(os.path.abspath(__file__))
R_SPHERE = 0.02


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dhat", type=float, default=0.0)
    ap.add_argument("--barrier", action="store_true", help="particle-radius log barrier flag")
    ap.add_argument("--radius", type=float, default=0.0005)
    ap.add_argument("--ke", type=float, default=1e5)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_cloth_grid(
        pos=wp.vec3(0.0, 0.0, 0.06), rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=16, dim_y=16, cell_x=0.005, cell_y=0.005, mass=0.2,
        tri_ke=1e4, tri_ka=1e4, tri_kd=1e-3, edge_ke=20.0, edge_kd=1e-2,
        particle_radius=args.radius)
    cfg = newton.ModelBuilder.ShapeConfig()
    cfg.ke = 1e5
    cfg.kd = 1e1
    cfg.mu = 0.5
    cfg.has_particle_collision = True
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, R_SPHERE), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=R_SPHERE, cfg=cfg)
    builder.color(include_bending=True)

    model = builder.finalize()
    model.soft_contact_ke = args.ke
    model.soft_contact_kd = 1e2
    model.soft_contact_mu = 0.8

    solver = SolverVBD(
        model=model,
        iterations=10,
        particle_enable_self_contact=False,
        rigid_body_particle_contact_buffer_size=1024,
        rigid_soft_contact_use_log_barrier=args.barrier,
        rigid_soft_contact_barrier_dhat=args.dhat,
    )
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", soft_contact_gap=0.01)
    state0 = model.state()
    state1 = model.state()
    control = model.control()
    contacts = pipeline.contacts()
    dt = 1.0 / (60.0 * args.substeps)

    t0 = time.time()
    for _ in range(args.frames):
        for _ in range(args.substeps):
            pipeline.collide(state0, contacts)
            solver.step(state0, state1, control, contacts, dt)
            state0, state1 = state1, state0
    wall = time.time() - t0

    pq = state0.particle_q.numpy()
    centre = np.array([0.0, 0.0, R_SPHERE])
    dist = np.linalg.norm(pq - centre, axis=1)
    pen = np.maximum(0.0, args.radius + R_SPHERE - dist)
    out = {
        "dhat": args.dhat, "barrier_flag": bool(args.barrier), "radius": args.radius, "ke": args.ke,
        "frames": args.frames, "dt": dt,
        "max_penetration_um": round(float(pen.max()) * 1e6, 2),
        "mean_penetration_um": round(float(pen.mean()) * 1e6, 2),
        "n_penetrating_particles": int((pen > 0).sum()),
        "cloth_zmin_mm": round(float(pq[:, 2].min()) * 1e3, 2),
        "n_contacts": int(contacts.soft_contact_count.numpy().sum()),
        "wall_s": round(wall, 2),
        "ms_per_frame": round(wall / args.frames * 1e3, 2),
    }
    print(json.dumps(out, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
