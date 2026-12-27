# 柔性体装配评测集扫描（brief）

用户：sim2real / 接触力学博士生。主线：NIST ATB1 刚体销孔（0.104 mm 间隙），MuJoCo 软接触 B0 vs barrier 硬接触。
已扫过刚体装配：主证据 FINEST（MIT，MuJoCo，0.01–2 mm 间隙）、指标 QBIT（Apache-2.0）。

## 新的问题
除了刚体装配，**柔性体（可变形体）装配**——特别是**汽车车门密封胶条（weatherstrip / door seal / EPDM 橡胶条）、
线束 / 电缆 / 软管（DLO）、密封圈 / 护套（grommet）压装**——有没有**开源的评测集 / 任务包 / 基准**，
能用来验证「硬接触 barrier 方法」以及「Newton（VBD/XPBD/粒子 barrier）能不能做柔性体装配」。

## 评判标准（每个候选逐条）
1. 任务是否是**柔性体装配 / 插入**（密封条压装、线束插接、护套/索环、软管、垫圈），还是通用变形物体（折叠衣物、抓取、开瓶）；
2. 是否**测接触物理量**（力、接触、穿透）或只测位姿/成功率；
3. 仿真后端与**柔性体物理**（VBD / XPBD / FEM / PBD / MPM / MuJoCo flex / SAPIEN FEM / Isaac deformable），
   能否接 barrier 或与我们方案对照；
4. 有无**真机/实测数据**；5. 许可；6. 活跃度（星 / 最近 push）；7. **CPU-only 本机可跑吗**（无 CUDA 13）；8. 公认度。
另外单独找：**汽车工业 / 材料厂商的开源任务包**（如 EPDM 密封条、weatherstrip 装配、grommet insertion、
door seal installation）、**变行线性物体（DLO）的插入/装配基准**、**Newton 自身的相关例子**（newton 仓自带的 cable/cloth/softbody/gripper 例）。

## 输出
1）候选表（每行 名字|链接|许可|后端/柔性体方法|任务|测力?|真机?|星/最近push|CPU|定位）；
2）对"能否用来验证 barrier 与 Newton 柔性体"的判断（逐候选一句话）；
3）若都不合适：给出开发方向建议（可复用的资产/仿真器接口/最接近的起点）。
每条事实带 URL；查不到写 UNVERIFIED。
