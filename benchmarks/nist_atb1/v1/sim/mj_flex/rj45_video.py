"""Render the RJ45 flexible-latch insertion: default flex contact vs 2D-IPC mode, side by side.

Output: docs/videos/rj45_default_vs_ipc.mp4 (1280x360, 30 fps) + poster jpg.
Panels share the model camera 'front'.  Overlays: insert displacement, and either
max contact penetration/force (default) or max flex contact multiplier (IPC).
"""
import json
import os
import shutil
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "..", "docs"))
VID = os.path.join(DOCS, "videos")
FRAMES = os.path.join(VID, "_frames_rj45")
W, H, FPS = 640, 360, 30
TARGET, RAMP_S, HOLD_S = 0.0162, 0.3, 1.2


def make_panel(model_path, label, color):
    m = mujoco.MjModel.from_xml_path(model_path)
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "ready")
    mujoco.mj_resetDataKeyframe(m, d, key)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = cid
    opt = mujoco.MjvOption()
    qadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "insert")]
    dt = m.opt.timestep
    n_steps = int(round((RAMP_S + HOLD_S) / dt))
    every = int(round(1.0 / FPS / dt))
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    ipc = bool(m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_IPC))
    frames = []
    for k in range(n_steps):
        t = k * dt
        d.ctrl[0] = TARGET * min(1.0, t / RAMP_S)
        mujoco.mj_step(m, d)
        if k % every == 0:
            r.update_scene(d, camera=cam, scene_option=opt)
            img = Image.fromarray(r.render()).convert("RGB")
            dr = ImageDraw.Draw(img, "RGBA")
            pen = 0.0
            fmax = 0.0
            for i in range(d.ncon):
                c = d.contact[i]
                pen = max(pen, -c.dist)
                arr = np.zeros(6)
                mujoco.mj_contactForce(m, d, i, arr)
                fmax = max(fmax, abs(arr[0]))
            lam = float(np.abs(d.flexvert_lambda).max()) if d.flexvert_lambda is not None else 0.0
            dr.rectangle([6, 6, 330, 82], fill=(10, 16, 26, 205))
            dr.text((12, 10), label, font=font, fill=color)
            dr.text((12, 32), f"t = {t:4.2f} s   insert = {d.qpos[qadr]*1e3:5.2f} mm", font=font_s, fill=(220, 230, 240))
            if ipc:
                dr.text((12, 50), f"flex contact lambda max = {lam:4.2f}", font=font_s, fill=(190, 220, 255))
                dr.text((12, 64), "(contacts solved inside IPC: contact list empty)", font=font_s, fill=(150, 170, 190))
            else:
                dr.text((12, 50), f"penetration = {pen*1e6:6.1f} um   contact F = {fmax:5.1f} N", font=font_s, fill=(255, 190, 190))
                dr.text((12, 64), f"contacts = {d.ncon}", font=font_s, fill=(150, 170, 190))
            frames.append(img)
    r.close()
    return frames


def main():
    os.makedirs(VID, exist_ok=True)
    shutil.rmtree(FRAMES, ignore_errors=True)
    os.makedirs(FRAMES)
    a = make_panel(os.path.join(HERE, "rj45_v41.xml"), "default flex contact (soft penalty)", (255, 210, 120))
    b = make_panel(os.path.join(HERE, "rj45_ipc.xml"), "MuJoCo 4.1 experimental 2D IPC (AL+CCD)", (140, 230, 170))
    n = min(len(a), len(b))
    for i in range(n):
        canvas = Image.new("RGB", (W * 2, H), (0, 0, 0))
        canvas.paste(a[i], (0, 0)); canvas.paste(b[i], (W, 0))
        canvas.save(os.path.join(FRAMES, f"{i:04d}.png"))
    canvas.save(os.path.join(VID, "posters", "rj45_cmp.jpg"))
    mp4 = os.path.join(VID, "rj45_default_vs_ipc.mp4")
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    subprocess.run([ffmpeg, "-y", "-framerate", str(FPS), "-i", os.path.join(FRAMES, "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", mp4],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("saved", mp4, n, "frames")


if __name__ == "__main__":
    main()
