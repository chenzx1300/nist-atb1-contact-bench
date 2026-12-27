# sim2real / Newton 求解器研究项目

本目录完成了 NVIDIA Newton 的源码落地、MuJoCo 后端配置，以及一份从第一性原理出发的求解器分析文档（含 3 个可复现的数值实验）。

## 目录

```
sim2real/
├── newton/                     # newton-physics/newton, v1.10.0.dev0（源码）
├── .venv/                      # Python 3.14 虚拟环境（warp-lang / mujoco-warp / mujoco-core）
├── verify_mujoco_cpu.py        # MuJoCo 后端冒烟测试：方块下落并停在地面
├── experiments/
│   ├── lcp_pgs.py              # 实验 1：两接触点 LCP，PGS vs Newton
│   ├── mujoco_stack.py         # 实验 2：真实 MuJoCo，4 层箱堆叠，PGS/CG/Newton
│   ├── xpbd_chain.py           # 实验 3：XPBD 链，柔度 vs 迭代次数
│   ├── plots.py                # 生成文档用 SVG（results 读取上面的输出）
│   └── check_math.js           # 用 KaTeX 校验 HTML 中全部公式（可选）
└── docs/
    ├── newton_solvers_explained.html   # 主文档（离线可用，公式/图片本地化）
    ├── figures/                        # 7 张图（SVG）
    └── vendor/katex/                   # 本地 KaTeX，无需联网
```

## 环境

- Python 3.11+（本机 3.14.9）
- `pip install -e "./newton[sim]"` 会安装：`warp-lang 1.20.0`、`mujoco-core 4.1.0`、`mujoco-warp 4.1.0`
- GPU 路径要求 NVIDIA 驱动 **R580+（CUDA 13）**；本机驱动 12.7，因此使用 CPU：
  - Warp 设备为 `cpu`
  - MuJoCo 后端通过 `SolverMuJoCo(..., use_mujoco_cpu=True)` 运行原生 C 内核

## 复现

```bash
cd /home/deeplearning/sim2real
.venv/bin/python verify_mujoco_cpu.py

cd experiments
../.venv/bin/python lcp_pgs.py
../.venv/bin/python mujoco_stack.py
../.venv/bin/python xpbd_chain.py
../.venv/bin/python plots.py          # 重新生成 docs/figures/*.svg
```

## 查看文档

直接用浏览器打开：

```
/home/deeplearning/sim2real/docs/newton_solvers_explained.html
```

文档结构：环境落地 → 架构 → 9 个求解器全景 → 第一性原理（拉格朗日/离散/互补）→ MuJoCo 深剖（软约束、Delassus、PGS/Newton/CG、摩擦锥）→ XPBD/VBD/Featherstone/Kamino/Steel/MPM/Style3D/耦合 → 3 个数值案例 → 选型指南 → 参考。

## 主要结论（实测）

| 实验 | 结果 |
|---|---|
| 两接触点 LCP | PGS 收敛比 0.9048（= (39/41)²），60 次到 1e-5；Newton 活跃集 1 步精确 |
| MuJoCo 4 层箱堆叠 | Newton 平均 0.7 次/步，CG 1.6–2.6 次，PGS 在 100 次上限下平均 44 次；收敛后穿透均 0.48 mm |
| XPBD 链 | 给定 k，应变收敛到与迭代无关的平台（k=1e4 → 7.85%）；α=0 的 PBD 无平台，刚度随迭代漂移 |
