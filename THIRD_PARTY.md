# Third-party components

| component | where | license | source |
|---|---|---|---|
| MuJoCo 4.1 | pip dependency | Apache-2.0 | https://github.com/google-deepmind/mujoco |
| MuJoCo `model/flex/rj45.xml` + 5 `.obj` assets | `benchmarks/nist_atb1/v1/sim/mj_flex/` | Apache-2.0 (Copyright 2026 DeepMind Technologies) | https://github.com/google-deepmind/mujoco/tree/main/model/flex |
| mujoco_menagerie — Franka Emika Panda | `assets/mujoco_menagerie/franka_emika_panda/` | Apache-2.0 | https://github.com/google-deepmind/mujoco_menagerie |
| Newton | not vendored (clone, commit `26f4fbc`) | Apache-2.0 | https://github.com/newton-physics/newton |
| KaTeX (bundled JS/CSS/fonts) | `docs/vendor/katex/` | MIT | https://katex.org |
| NIST Assembly Task Board 1 CAD (STL) | not included | not stated at mirror | https://github.com/ManipulationNet/mnet_client |

Edits to the downloaded `rj45.xml` for MuJoCo 4.1: removed the `<flex><contact ipc="true"/></flex>` default block
(attribute introduced in MuJoCo main; unsupported in 4.1.0) and added `rj45_ipc.xml` with
`<flag ipc="enable"/>` inside `<option>` for the experimental 2D IPC run.

Benchmark survey snapshots in `benchmarks/nist_atb1/v1/research/raw/` are excerpts of public GitHub READMEs / metadata
and Hugging Face dataset cards, kept for provenance.
