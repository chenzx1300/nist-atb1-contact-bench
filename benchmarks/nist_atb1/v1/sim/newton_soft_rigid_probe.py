"""Probe: Newton VBD soft-cloth vs rigid shapes with and without the rigid--particle log barrier.

Reuses `newton/examples/vbd/example_vbd_soft_rigid_contact.py` (6 cloth bags, one per
rigid shape) headless on CPU, injects `rigid_soft_contact_use_log_barrier`, and records:
  - frame wall time
  - #soft contacts, per-frame min/max of the signed particle-to-body gap
  - final rigid-body heights (resting on the bag)
Run:  .venv/bin/python benchmarks/nist_atb1/v1/sim/newton_soft_rigid_probe.py --frames 140 --log-barrier
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import warp as wp
import newton

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
NEWTON_ROOT = os.environ.get("NEWTON_ROOT", os.path.join(REPO, "newton"))
EX = os.path.join(NEWTON_ROOT, "newton", "examples", "vbd", "example_vbd_soft_rigid_contact.py")


def load_example():
    # the example imports pxr (USD) only for the usd viewer path; stub it for the headless probe
    import types
    for name in ("pxr", "pxr.Usd", "pxr.UsdGeom"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
    spec = importlib.util.spec_from_file_location("vbd_soft_rigid_example", EX)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=140)
    ap.add_argument("--log-barrier", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--radius", type=float, default=None, help="override particle_radius (m)")
    ap.add_argument("--dhat", type=float, default=0.0, help="IPC-style rigid_soft_contact_barrier_dhat (m)")
    ap.add_argument("--ke", type=float, default=None, help="override soft_contact_ke (contact stiffness)")
    args = ap.parse_args()

    ex = load_example()
    if args.radius is not None:
        ex.PARAMS["particle_radius"] = float(args.radius)
    if args.ke is not None:
        ex.PARAMS["soft_contact_ke"] = float(args.ke)
    # inject the barrier flag into every SolverVBD constructed by the example
    orig = newton.solvers.SolverVBD

    def patched(*a, **k):
        k.setdefault("rigid_soft_contact_use_log_barrier", bool(args.log_barrier))
        k.setdefault("rigid_soft_contact_barrier_dhat", float(args.dhat))
        return orig(*a, **k)

    newton.solvers.SolverVBD = patched

    parser = ex.Example.create_parser()
    sys.argv = ["probe", "--viewer", "null", "--device", args.device, "--test"]
    viewer, pargs = newton.examples.init(parser)

    obj = ex.Example(viewer, pargs)

    t0 = time.time()
    times = []
    counts = []
    gap_min = []
    for f in range(args.frames):
        tf = time.time()
        obj.step()
        times.append(time.time() - tf)
        c = int(obj.contacts.soft_contact_count.numpy()[0]) if obj.contacts.soft_contact_count.size == 1 else int(obj.contacts.soft_contact_count.numpy()[1])
        counts.append(c)
        if c:
            cnt = min(c, obj.contacts.soft_contact_max)
            res = obj.contacts.soft_contact_barycentric.numpy()[:cnt]
            res = res.reshape(-1, 3) if res.ndim != 2 else res
            idx = obj.contacts.soft_contact_indices.numpy().reshape(-1, 3)[:cnt]
            pq = obj.state_0.particle_q.numpy()
            valid = idx >= 0
            ps = np.zeros((cnt, 3))
            for k in range(3):
                m = valid[:, k]
                ps[m] += res[m, k:k + 1] * pq[idx[m, k]]
            bp = obj.contacts.soft_contact_body_pos.numpy().reshape(-1, 3)[:cnt]
            nn = obj.contacts.soft_contact_normal.numpy().reshape(-1, 3)[:cnt]
            gap = np.einsum("ij,ij->i", ps - bp, nn)
            gap_min.append(float(gap.min()))
        else:
            gap_min.append(None)

    body_q = obj.state_0.body_q.numpy()
    zs = {obj.params["shape_names"][i]: float(body_q[bi][2]) for i, bi in enumerate(obj.info["body_indices"])}
    out = {
        "log_barrier": bool(args.log_barrier),
        "frames": args.frames,
        "wall_s": round(time.time() - t0, 1),
        "frame_ms_median": round(float(np.median(times)) * 1e3, 1),
        "soft_contacts_last": counts[-5:],
        "gap_min_last": gap_min[-5:],
        "gap_min_overall": min([g for g in gap_min if g is not None], default=None),
        "body_z_final": zs,
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
