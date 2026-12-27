"""Proof-of-pipeline clip: render the B0 soft-contact proxy with overlays.

This is a pipeline test, not a benchmark result: it shows that MuJoCo can render
the contact zone on this CPU-only box (EGL) and that penetration/force overlays
can be burned in. The final video track uses a Franka + NIST CAD.
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import json
import math
import shutil
import subprocess
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(__file__))
from peg_hole_proxy import build_xml  # noqa: E402

W, H, FPS = 640, 360, 30
DURATION = 3.0
OFFSET_MM = 0.10
SPEED_MM_S = 5.0
DT = 1e-4
FRAME_EVERY = int(round((1.0 / FPS) / DT))

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "videos"))
FRAME_DIR = os.path.join(OUT_DIR, "_frames_tmp")
os.makedirs(FRAME_DIR, exist_ok=True)
for f in os.listdir(FRAME_DIR):
    os.remove(os.path.join(FRAME_DIR, f))


def main():
    model = mujoco.MjModel.from_xml_string(build_xml())
    data = mujoco.MjData(model)
    peg_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "peg_geom")
    data.qpos[0] = OFFSET_MM * 1e-3
    data.qpos[1] = 0.0
    data.qpos[2] = 0.010
    mujoco.mj_forward(model, data)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, -0.0012]
    cam.distance = 0.018
    cam.azimuth = 70
    cam.elevation = -18
    model.vis.map.znear = 0.001
    model.vis.map.zfar = 1.0

    renderer = mujoco.Renderer(model, H, W)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)

    z0, z_end, speed = 0.010, -0.0030, SPEED_MM_S * 1e-3
    n_steps = int(DURATION / DT)
    max_pen_um = 0.0
    max_force = 0.0
    frame = 0

    for k in range(n_steps):
        t = k * DT
        data.ctrl[0] = OFFSET_MM * 1e-3
        data.ctrl[1] = 0.0
        data.ctrl[2] = max(z_end, z0 - speed * t)
        mujoco.mj_step(model, data)

        for i in range(data.ncon):
            c = data.contact[i]
            if peg_gid not in (c.geom1, c.geom2):
                continue
            max_pen_um = max(max_pen_um, -c.dist * 1e6)
            arr = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, arr)
            max_force = max(max_force, abs(arr[0]))

        if k % FRAME_EVERY == 0:
            renderer.update_scene(data, camera=cam)
            img = Image.fromarray(renderer.render())
            d = ImageDraw.Draw(img, "RGBA")
            d.rectangle([8, 8, 300, 86], fill=(15, 23, 42, 200))
            d.text((16, 14), "B0 . MuJoCo soft contact (proxy)", font=font, fill=(255, 255, 255))
            d.text((16, 36), f"4 mm peg . offset {OFFSET_MM:.2f} mm . {SPEED_MM_S:.0f} mm/s", font=font_small, fill=(203, 213, 225))
            d.text((16, 54), f"t = {t:4.2f} s   depth = {max(0.0, -data.qpos[2])*1e3:5.2f} mm", font=font_small, fill=(203, 213, 225))
            d.text((16, 70), f"penetration = {max_pen_um:5.1f} um   F = {max_force:5.3f} N", font=font_small, fill=(252, 165, 165))
            img.save(os.path.join(FRAME_DIR, f"{frame:04d}.png"))
            frame += 1

    renderer.close()
    mp4 = os.path.join(OUT_DIR, "proxy_b0_offset010.mp4")
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    subprocess.run([ffmpeg, "-y", "-framerate", str(FPS), "-i", os.path.join(FRAME_DIR, "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", mp4],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    meta = {"frames": frame, "fps": FPS, "duration_s": frame / FPS,
            "max_penetration_um": max_pen_um, "max_force_n": max_force,
            "offset_mm": OFFSET_MM, "speed_mm_s": SPEED_MM_S, "file": mp4}
    with open(os.path.join(OUT_DIR, "proxy_b0_offset010.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
