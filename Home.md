# Efficient Pretrain · 本地读书主页

> 本地 Vault 路径：`/Users/hym/Documents/reading`（同步对应 GitHub `ddrEricNo1/reading` 与 Cloudflare Pages 跨端网页版）

## 阅读进度清单

### 一、SSM 与线性注意力演进
- [ ] [[notes/01-mamba1-and-gpu-hardware|01 · Mamba-1：ODE 直觉、S6 递推、现代 GPU 硬件底层与实验数据]]
- [ ] [[notes/02-tp-and-cp-parallelism|02 · 分布式并行基础：TP（张量并行）与 CP（上下文并行）]]
- [ ] [[notes/03-mamba2-ssd|03 · Mamba-2：对照 Mamba-1 的五大手术、SSD 对偶与分块矩阵乘]]
- [ ] [[notes/04-retnet|04 · RetNet：三形态分块先驱、GroupNorm 防溢出与 Mamba-2 血缘]]
- [ ] [[notes/05-mamba3|05 · Mamba-3：梯形离散化、复数旋转 RoPE 等价与 MIMO]]

### 二、快权重记忆与精准擦写
- [ ] [[notes/06-deltanet-gdn-kda-gdn2|06 · 快权重主线：DeltaNet → GDN → KDA → GDN-2（含 KDA+ 失稳警示）]]

### 三、每日大厂技术报告与工程调研
- [ ] [[reports/2026-12-26|2026-12-26 日报（10 篇：AttentionIndex / NOSA / FSA / NSD / SLA / KDN / BF16 GProj / Qwen3.8-Next / MXFP8 RL / MoRE）]]
- [ ] [[reports/2026-12-25|2026-12-25 日报（10 篇：MSA2 / N-LSA / PISA / KDA+ / SDG / cuDNN / Cannot Forget / M4 / FacetMoE / PID-Balancer）]]

---

## 我的读书记录

- 新建读书记录时复制模板：[[journal/TEMPLATE-reading-log|读书记录模板]]
- 网页站构建命令（每次增补笔记后在终端运行一次再 push）：
  ```bash
  python3 scripts/build_site.py --src . --out .
  ```
