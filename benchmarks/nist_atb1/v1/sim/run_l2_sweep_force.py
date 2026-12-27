import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import panda_l2 as L

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "panda_l2_sweep_force.json")
rows = []
for contact in ["soft", "barrier"]:
    for offset in [0.0, 0.05, 0.08, 0.10]:
        r, _ = L.run(contact, offset, render=False)
        r.pop("dbg", None)
        r["offset_mm"] = offset
        rows.append(r)
        print(contact, offset, r["insert_depth_mm"], r["strict_success"], flush=True)

payload = {
    "benchmark": "nist_atb1",
    "version": "v1",
    "tier": "L2_pick_grasp_insert",
    "note": "72-gon proxy hole, free peg held by finger friction; NOT NIST CAD",
    "saved_at_unix": int(time.time()),
    "config": {"dt": 0.0005, "friction_peg": 1.0, "grip": "force 10 N", "peg_density": 7800,
               "friction": "current panda_l2.py defaults"},
    "rows": rows,
}
with open(OUT, "w") as f:
    json.dump(payload, f, indent=2)
print("saved", os.path.abspath(OUT), len(rows), "rows")
