"""G0 item: 1 deg tilt + compliant holder sweep (L1, rigid IK, peg is a child of the hand).

Matrix: tilt in {0, 1} deg x compliant in {off, on} x contact in {soft, barrier}
        x offset in {0, 0.05, 0.08, 0.10} mm, solver PGS, dt = 0.5 ms, 5 mm/s.
Appends one JSON per cell to results/panda_tilt_sweep.json (resumable).
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import panda_insert as P  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "panda_tilt_sweep.json")
COMP = {"kx": 200.0, "kth": 20.0}

def main():
    cells = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(c["tilt_deg"], bool(c["compliant"]), c["contact"], c["offset_mm"]) for c in cells}
    for tilt in (0.0, 1.0):
        for compliant in (None, COMP):
            for contact in ("soft", "barrier"):
                for offset in (0.0, 0.05, 0.08, 0.10):
                    key = (tilt, bool(compliant), contact, offset)
                    if key in done:
                        continue
                    t0 = time.time()
                    r, _ = P.run("pgs", offset, 5.0, 13.0, contact=contact, tilt_deg=tilt, compliant=compliant)
                    r.pop("trace", None)
                    r["wall_s"] = round(time.time() - t0, 1)
                    cells.append(r)
                    with open(OUT, "w") as f:
                        json.dump(cells, f, indent=1)
                    print(f"tilt={tilt} comp={bool(compliant)} {contact:7s} off={offset:.2f} -> depth={r['final_depth_mm']:.2f} pen={r['max_penetration_um']:.1f}um F={r['max_contact_force_n']:.2f}N strict={r['strict_success']} ({r['wall_s']}s)", flush=True)

if __name__ == "__main__":
    main()
