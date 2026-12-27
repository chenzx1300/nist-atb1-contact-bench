"""Sweep the d_hat barrier on the pinned-cloth / heavy-sphere VBD stress scene.

Fixed scene: ke=1e3 (soft quadratic contact, so the quadratic baseline penetrates ~8 mm),
sphere 20 kg at 8 m/s, dt = 1 ms, 80 frames (0.08 s).  Runs d_hat = 0 (quadratic) then a
descending list of d_hat values; a NaN row marks the stability threshold (d_hat below the
per-step approach distance).
Output: ../results/newton_dhat_sweep.json
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "newton_dhat_cloth_sphere.py")
OUT = os.path.join(HERE, "..", "results", "newton_dhat_sweep.json")
PY = sys.executable

DHATS = [0.0, 0.02, 0.015, 0.012, 0.01, 0.009, 0.008, 0.007, 0.006]
BASE = ["--ke", "1e3", "--dt", "0.001", "--frames", "80"]


def main():
    rows = []
    for dh in DHATS:
        cmd = [PY, SIM] + BASE + ["--dhat", str(dh)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        line = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if not line:
            print("FAILED", dh, r.stderr[-300:])
            rows.append({"dhat_mm": dh * 1e3, "error": r.stderr[-200:]})
            continue
        row = json.loads(line[-1])
        row["dhat_mm"] = round(dh * 1e3, 2)
        rows.append(row)
        print(f"dhat={dh*1e3:5.2f} mm  nan={row['nan']}  worst_pen={row['worst_penetration_um']:.1f} um  "
              f"z={row['body_z_final_m']}  caught={row['caught']}  ms/frame={row['ms_per_frame']}", flush=True)
    with open(OUT, "w") as f:
        json.dump({"task": "Newton VBD d_hat barrier sweep on pinned cloth vs 20 kg sphere (ke=1e3, dt=1 ms, 80 frames)",
                   "scene": "newton_dhat_cloth_sphere.py (mirrors test_solver_vbd.py _build_sphere_drop_on_cloth)",
                   "note": "worst_penetration is geometric: max over frames of max(0, R - |p - c|), R=0.25 m",
                   "rows": rows}, f, indent=1)
    print("saved", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
