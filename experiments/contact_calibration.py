"""接触刚度标定：把工业界熟悉的 K [N/m] 映射到 MuJoCo 的 solref。

MuJoCo 的 solref(timeconst, dampratio) 不是物理刚度：实测 K_eff 与 1/tau^2 只在
小范围内近似，且会因 solimp 阻抗正则而饱和。本脚本用一次单自由度探针仿真
（自由小球 + 已知法向力）二分标定 timeconst，使实际接触刚度等于目标值。

用法：
    python contact_calibration.py
输出：每个目标 K 的标定 tau、标定后实测 K_eff、以及可达到的最大刚度。
"""

import numpy as np
import mujoco

DT = 1e-3
R = 0.05
FORCE = 5.0


def probe(mass, tau, dt=DT, steps=3000):
    xml = f"""
<mujoco>
  <option timestep="{dt}" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 {R}">
      <freejoint/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="0.0001 0.0001 0.0001"/>
      <geom name="s" type="sphere" size="{R}" solref="{tau} 1" friction="1 0.01 0.001"/>
    </body>
  </worldbody>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    d.xfrc_applied[1] = [0, 0, -FORCE, 0, 0, 0]
    for _ in range(steps):
        mujoco.mj_step(m, d)
    pen = R - d.qpos[2]
    f = 0.0
    for i in range(d.ncon):
        ff = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, ff)
        f += abs(ff[0])
    return f / max(pen, 1e-12)


def calibrate(K_target, mass, dt=DT, lo=None, hi=0.5, iters=18):
    lo = lo or 2.0 * dt
    K_lo, K_hi = probe(mass, lo, dt), probe(mass, hi, dt)
    if K_target >= K_lo:
        return lo, K_lo, False  # 目标超过该 dt 下可达上限
    if K_target <= K_hi:
        return hi, K_hi, False  # 目标比默认还软
    for _ in range(iters):
        mid = np.sqrt(lo * hi)  # 对数二分，符合 K ~ 1/tau^2
        K_mid = probe(mass, mid, dt)
        if K_mid < K_target:
            hi = mid          # 太软 -> 减小 timeconst
        else:
            lo = mid
    tau = np.sqrt(lo * hi)
    return tau, probe(mass, tau, dt), True


def main():
    mass = 1 / 3  # 铰链末端的有效质量
    print(f"probe mass = {mass:.4f} kg, dt = {DT}")
    Kmax = probe(mass, 2 * DT)
    print(f"max achievable stiffness at dt={DT}: {Kmax/1e3:.1f} kN/m\n")
    print(f"{'K_target':>10} {'tau':>10} {'K_eff':>10} {'error':>8} {'reachable':>10}")
    for K in (5e3, 2e4, 5e4, 1e5):
        tau, Keff, ok = calibrate(K, mass)
        print(f"{K:10.0f} {tau:10.5f} {Keff:10.0f} {Keff/K-1:8.1%} {str(ok):>10}")
    print("\n结论：K_eff 在 dt=1ms、默认 solimp 下上限约 "
          f"{Kmax/1e3:.0f} kN/m；要更硬的接触必须减小 dt 或提高阻抗。")


if __name__ == "__main__":
    main()
