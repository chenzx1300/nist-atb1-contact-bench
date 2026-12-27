"""Render the L2 (free peg) soft-vs-barrier videos at offset 0.10 mm."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import panda_l2 as L  # noqa: E402

V = os.path.join(HERE, "..", "videos") + os.sep

for c in ["soft", "barrier"]:
    r, _ = L.run(c, 0.10, render=True, video_out=V + f"panda_l2_{c}_offset010.mp4")
    print(c, {k: v for k, v in r.items() if k != "dbg"}, flush=True)
print("DONE", flush=True)
