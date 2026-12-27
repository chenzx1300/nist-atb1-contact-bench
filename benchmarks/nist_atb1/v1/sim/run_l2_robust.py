import json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import panda_l2 as L

conds = [(-0.5, 0.0), (0.5, 0.0), (0.0, -1.5), (0.0, 0.0), (0.0, 1.5)]
rows = []
for contact in ["soft", "barrier"]:
    for dx, dz in conds:
        r, _ = L.run(contact, 0.10, grip_force=10.0, grasp_dx_mm=dx, grasp_dz_mm=dz, render=False)
        r.pop("dbg", None)
        r.update({"offset_mm": 0.10, "grasp_dx_mm": dx, "grasp_dz_mm": dz, "grip_force": 10.0})
        rows.append(r)
        print(contact, dx, dz, round(r["insert_depth_mm"], 2), r["grasp_ok"], r["strict_success"], flush=True)

out = os.path.join(os.path.dirname(__file__), "..", "results", "panda_l2_robustness.json")
with open(out, "w") as f:
    json.dump({"benchmark": "nist_atb1", "version": "v1", "tier": "L2_robustness",
               "note": "72-gon proxy hole; force-controlled grip 10 N; offset 0.10 mm; grasp perturbations only; NOT NIST CAD",
               "saved_at_unix": int(time.time()), "rows": rows}, f, indent=2)
print("saved", os.path.abspath(out), len(rows), "rows")
