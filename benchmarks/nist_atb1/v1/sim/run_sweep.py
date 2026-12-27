"""L1 solver sweep (PGS / CG / Newton soft vs barrier) at offsets 0.05 / 0.08 / 0.10 mm.

Usage (from repo root):  .venv/bin/python benchmarks/nist_atb1/v1/sim/run_sweep.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import panda_insert as P  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "panda_solver_sweep.json")

def main():
    out = {}
    for off in [0.05, 0.08, 0.10]:
        out[str(off)] = {}
        for sol in ["pgs", "cg", "newton"]:
            r, _ = P.run(sol, off, 5.0, 13.0, render=False, contact="soft")
            rec = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in r.items() if k != "trace"}
            rec["trace"] = r["trace"]
            out[str(off)][sol] = rec
            print("soft", off, sol, round(r["final_depth_mm"], 2), round(r["max_penetration_um"], 2), round(r["max_contact_force_n"], 2), flush=True)
        r, _ = P.run("pgs", off, 5.0, 13.0, render=False, contact="barrier")
        rec = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in r.items() if k != "trace"}
        rec["trace"] = r["trace"]
        out[str(off)]["barrier"] = rec
        print("barrier", off, round(r["final_depth_mm"], 2), round(r["max_penetration_um"], 2), round(r["max_contact_force_n"], 2), flush=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
