"""接触刚度桥接实验：用精确有效质量把物理刚度 K [N/m] 映射到 MuJoCo solref。

场景：一根长 L 的铰链连杆，末端小球压在地面上（无力矩平衡干扰，用外力控制）。
  - 接触点有效质量 m_eff = 1 / (J M^-1 J^T)（铰链：m/3，而刚体质量是 m）
  - 对每个目标刚度 K，用两种质量反解 solref 的 timeconst：
        tau = sqrt(m / (K * d * zeta^2))
  - 施加已知法向力 F，测静态穿透，拟合 K_eff = dF / d(delta)
对比 K_eff 与 K_target：精确 m_eff 应对得上，用总质量 m 会系统性偏软 3 倍。
"""

import numpy as np
import mujoco

G = 9.81
L = 1.0
MASS = 1.0
R_SPHERE = 0.05
DT = 1e-3


def build(solref, gravity=0.0):
    i_perp = MASS * L**2 / 12.0
    return f"""
<mujoco>
  <option timestep="{DT}" gravity="0 0 -{gravity}" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="link" pos="0 0 {R_SPHERE}">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.0"/>
      <inertial pos="{L/2} 0 0" mass="{MASS}" diaginertia="0.0001 {i_perp} {i_perp}"/>
      <geom name="rod" type="capsule" fromto="0 0 0 {L} 0 0" size="0.02" contype="0" conaffinity="0"/>
      <geom name="tip" type="sphere" pos="{L} 0 0" size="{R_SPHERE}"
            friction="1 0.01 0.001" solref="{solref[0]} {solref[1]}"/>
    </body>
  </worldbody>
</mujoco>
"""


def effective_mass(model, data, body_id, point):
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jacp, jacr, np.asarray(point, float), body_id)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)
    jn = jacp[2]  # 竖直方向
    A = float(jn @ np.linalg.solve(M, jn))
    return 1.0 / A


def run(solref, force, steps=4000):
    model = mujoco.MjModel.from_xml_string(build(solref))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body("link").id
    # 末端向下力 F 等效到质心：力 + 力矩 (r x f)，r=(L/2,0,0), f=(0,0,-F) -> tau_y = L/2*F
    wrench = np.zeros(6)
    wrench[2] = -force
    wrench[4] = L / 2.0 * force
    data.xfrc_applied[body] = wrench
    for _ in range(steps):
        mujoco.mj_step(model, data)
    tip = data.geom_xpos[model.geom("tip").id]
    pen = R_SPHERE - tip[2]
    fc = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        if model.geom("tip").id in (c.geom1, c.geom2):
            f = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, f)
            fc += abs(f[0])
    return pen, fc


def solref_from_K(K, m, d=0.9, zeta=1.0):
    return (float(np.sqrt(m / (K * d * zeta**2))), zeta)


def main():
    model = mujoco.MjModel.from_xml_string(build((0.02, 1.0)))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    m_eff = effective_mass(model, data, model.body("link").id,
                           data.xpos[model.body("link").id] + np.array([L, 0, 0]))
    print(f"m_eff = {m_eff:.4f} kg, body mass = {MASS:.2f} kg, ratio = {MASS/m_eff:.2f}")

    print(f"\n{'K_target':>10} {'tau_exact':>10} {'tau_naive':>10} {'K_eff_exact':>12} {'K_eff_naive':>12} {'err_e':>7} {'err_n':>7}")
    for K in (5e3, 2e4, 1e5):
        tau_e = solref_from_K(K, m_eff)[0]
        tau_n = solref_from_K(K, MASS)[0]
        pe, pn = [], []
        forces = (2.0, 4.0, 8.0)
        for F in forces:
            de, _ = run((tau_e, 1.0), F)
            dn, _ = run((tau_n, 1.0), F)
            pe.append(de); pn.append(dn)
        Ke = np.polyfit(pe, forces, 1)[0]
        Kn = np.polyfit(pn, forces, 1)[0]
        print(f"{K:10.0f} {tau_e:10.5f} {tau_n:10.5f} {Ke:12.0f} {Kn:12.0f} {Ke/K-1:7.1%} {Kn/K-1:7.1%}")
        print(f"   penetration exact: {np.round(np.array(pe)*1e3, 3)} mm | naive: {np.round(np.array(pn)*1e3, 3)} mm")


if __name__ == "__main__":
    main()
