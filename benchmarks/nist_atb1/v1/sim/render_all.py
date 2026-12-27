"""Render the L1 four-way comparison videos (PGS / CG / Newton / barrier, offset 0.10 mm)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import panda_insert as P  # noqa: E402

V = os.path.join(HERE, "..", "videos") + os.sep

for sol in ["pgs", "cg", "newton"]:
    r, _ = P.run(sol, 0.10, 5.0, 13.0, render=True, video_out=V + f"panda_{sol}_offset010.mp4", contact="soft")
    print(sol, round(r["final_depth_mm"], 2), flush=True)
r, _ = P.run("pgs", 0.10, 5.0, 13.0, render=True, video_out=V + "panda_barrier_offset010.mp4", contact="barrier")
print("barrier", round(r["final_depth_mm"], 2), flush=True)
print("DONE", flush=True)
