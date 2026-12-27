"""Verify the MuJoCo backend of Newton on CPU (no CUDA driver required)."""

import warp as wp

import newton
import newton.solvers

wp.init()

builder = newton.ModelBuilder()

# a 10 cm cube dropped from 0.5 m onto the ground
body = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, 0.5), q=wp.quat_identity()))
builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
builder.add_ground_plane()

model = builder.finalize()
solver = newton.solvers.SolverMuJoCo(
    model,
    use_mujoco_cpu=True,      # native MuJoCo C backend, works without a GPU
    integrator="implicitfast",
    cone="pyramidal",
    njmax=64,
    nconmax=32,
)

state_0, state_1 = model.state(), model.state()
control = model.control()
dt = 1.0 / 1000.0

for i in range(1000):
    state_0.clear_forces()
    solver.step(state_0, state_1, control, None, dt)
    state_0, state_1 = state_1, state_0
    if i % 100 == 0 or i == 999:
        q = state_0.body_q.numpy()[0]
        print(f"t={i*dt:5.2f}s  z={q[2]: .4f} m")

q = state_0.body_q.numpy()[0]
assert abs(q[2] - 0.05) < 0.02, f"cube should rest on the ground, z={q[2]}"
print("OK: MuJoCo CPU backend stepped, cube rests at z =", q[2])
