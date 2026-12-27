"""Render soft_seal_insert v0: default flex contact vs ipc flag, side by side."""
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
sys.path.insert(0, HERE)
import seal_bench as S  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
VID = os.path.join(ROOT, "docs", "videos")
FRAMES = os.path.join(VID, "_frames_seal")
W, H, FPS = 640, 360, 30


def panel(ipc, label, color):
    m = mujoco.MjModel.from_xml_string(S.build_xml(ipc=ipc))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.012]
    cam.distance = 0.085
    cam.azimuth = 128
    cam.elevation = -24
    dt = m.opt.timestep
    n = int(round((0.5 + 0.3) / dt))
    every = int(round(1.0 / FPS / dt))
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "press")
    qadr = m.jnt_qposadr[jid]
    z_start = float(d.qpos[qadr])
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
    frames = []
    for k in range(n):
        t = k * dt
        d.ctrl[0] = z_start - 0.020 * min(1.0, t / 0.5)
        mujoco.mj_step(m, d)
        if k % every == 0:
            r.update_scene(d, camera=cam)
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
            dr.rectangle([6, 6, 330, 84], fill=(10, 16, 26, 205))
            dr.text((12, 10), label, font=font, fill=color)
            dr.text((12, 32), f"t = {t:4.2f} s   press = {(z_start - d.qpos[qadr])*1e3:5.2f} mm", font=font_s, fill=(220, 230, 240))
            dr.text((12, 50), f"seal zmin = {float(d.flexvert_xpos[:,2].min())*1e3:5.2f} mm   contacts = {d.ncon}", font=font_s, fill=(200, 215, 230))
            if ipc:
                dr.text((12, 66), f"lambda max = {lam:4.2f}   pen(read from contact) = {pen*1e6:5.0f} um", font=font_s, fill=(180, 225, 255))
            else:
                dr.text((12, 66), f"penetration = {pen*1e6:5.0f} um   contact F = {fmax:4.1f} N", font=font_s, fill=(255, 190, 190))
            frames.append(img)
    r.close()
    return frames


def main():
    shutil.rmtree(FRAMES, ignore_errors=True)
    os.makedirs(FRAMES, exist_ok=True)
    a = panel(False, "default flex contact (soft penalty)", (255, 210, 120))
    b = panel(True, "ipc flag: seal-channel hard, pusher-seal still soft", (140, 230, 170))
    n = min(len(a), len(b))
    for i in range(n):
        c = Image.new("RGB", (W * 2, H)); c.paste(a[i], (0, 0)); c.paste(b[i], (W, 0))
        c.save(os.path.join(FRAMES, f"{i:04d}.png"))
    c.save(os.path.join(VID, "posters", "seal_cmp.jpg"))
    mp4 = os.path.join(VID, "seal_default_vs_ipc.mp4")
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    subprocess.run([ffmpeg, "-y", "-framerate", str(FPS), "-i", os.path.join(FRAMES, "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", mp4],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("saved", mp4, n)


if __name__ == "__main__":
    main()
