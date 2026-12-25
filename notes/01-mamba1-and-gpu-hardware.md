# Mamba-1 完整精读笔记：ODE 直觉、算法实现与现代 GPU 硬件底层

> 参考论文：*Mamba: Linear-Time Sequence Modeling with Selective State Spaces*（Gu & Dao, 2023.12, `arXiv:2312.00752`）  
> 参考实现：`state-spaces/mamba`（`mamba_simple.py` / `selective_scan_interface.py`）

---

## 一、前置直觉：ODE 是什么？离散 Token 为什么要用 ODE？

### 1. ODE（常微分方程）的物理直觉
**ODE = Ordinary Differential Equation（常微分方程）**：
- **普通方程**求的是一个静态数；**微分方程**求的是一个**随时间演化的函数 `h(t)`**，它描述“此刻的变化速度 `dh/dt` 如何由当前状态 `h(t)` 与外部输入 `x(t)` 共同决定”。
- **“常（Ordinary）”** 指只对**一个自变量**（时间 `t`）求导，区别于同时对时间/空间求导的偏微分方程（PDE）。
- **水箱类比**：把记忆状态 `h(t)` 想成水箱水位——底部小孔按水位比例漏水 `A·h(t)`（`A < 0`），顶部水龙头注水 `B·x(t)`：

```text
一阶线性常微分方程（所有 SSM 的起点）：
  dh(t)/dt = A · h(t) + B · x(t)
  └────┬───┘   └──┬──┘    └──┬──┘
   此刻变化率   按比例漏水  水龙头注水

关掉水龙头（x = 0）时的唯一闭式解：
  h(t) = exp(A · t) · h(0)

对比朴素差分 vs 精确积分：
  朴素差分：h(t + Δ) ≈ (1 + Δ·A) · h(t) + (Δ·B) · x(t)   [Δ 稍大就会 < 0 甚至发散]
  精确积分：h(t + Δ) = exp(Δ·A)  · h(t) + B̄ · x(t)       [A < 0 时恒有 0 < exp(Δ·A) < 1]
```

### 2. Token 本身是离散的，为什么要先建连续 ODE 再离散化？
1. **历史出身与 HiPPO 长记忆理论**：SSM 源自音频/传感器等连续信号建模。随机初始化的离散 RNN 矩阵连乘几千步极易梯度消失或爆炸；而在连续微积分框架下，HiPPO 用正交多项式逼近严格推导出了最优历史压缩矩阵 `A`（在 Mamba 中简化为对角 `A_n = -(1, 2, …, N)`），离散化后天然具备跨数千步的长记忆。
2. **稳定且跨数量级的多尺度衰减谱**：直接写 `aₜ = sigmoid(w·xₜ)` 容易扎堆在 `0.5`（10 步就忘光，`0.5¹⁰ ≈ 0.001`），拉近 1 又会梯度饱和。而 `Āₜ = exp(Δₜ · A)` 天然把衰减锁死在 `(0, 1)`，用温和的 `Δₜ ∈ [0.001, 0.1]` 即可平滑铺开从几步到上万步的半衰期，且在 `Δ → 0` 处梯度通畅。
3. **分辨率无关与“语义时间拉伸器”**：
   - 连续信号（如 16 kHz → 8 kHz 音频）只需缩放步长 `Δ` 即可零样本跨采样率泛化；
   - 离散文本中，把序列看作对连续语义流的不均匀采样：废话 token 对应 `Δ → 0`（时间暂停、跳过噪声），关键转折对应大 `Δ`（冲掉旧状态、重仓写入）。
4. **复用数值分析与控制论武器库做系统升级**：
   - 换高阶离散化（1 阶 Euler → 2 阶梯形积分）直接推出 **Mamba-3** 的两拍更新 `αₜ·Sₜ₋₁ + βₜ·kₜ₋₁vₜ₋₁ᵀ + γₜ·kₜvₜᵀ`；
   - 把特征值从负实轴 `A < 0` 扩到左半复平面 `A ∈ ℂ`（欠阻尼旋转），直接推出 **Mamba-3** 的复数相位旋转与状态追踪能力。
5. **与后代快权重路线的分水岭**：到了 **GDN / KDA / GDN-2**，研究者把语言建模更直接地视为“对键值记忆表做 Online SGD”，不再执着于精确 ODE 离散化，但**完整保留了 ODE 最值钱的遗产——`exp(-Δ · exp(A_log))` 形式的多尺度对数衰减参数化**。

---

## 二、Mamba-1 核心动机、离散化与单步递推公式

经典 SSM（如 S4）的 `(A, B, C, Δ)` 全部与输入无关（LTI），虽能用 FFT 做卷积，但无法按当前 token 内容决定“记住还是跳过”（选择性复制、Induction Head 能力弱）。

Mamba-1 把 `Δ, B, C` 变为输入 `xₜ` 的函数（**S6: Selective Scan**），采用 **SISO（单输入单输出）** 结构：每个通道 `d ∈ [1..D]` 独立维护一个 `N` 维状态向量 `hₜ[d, :] ∈ ℝᴺ`，拼起来等价于快权重矩阵 `Sₜ ∈ ℝ^(D×N)`。

```text
1) 连续 ODE（通道 d 独立）：
   dh(τ)/dτ = A · h(τ) + B · x(τ),     A[d, n] = -exp(A_log[d, n]) < 0

2) 精确 ZOH 离散化（论文 Eq. 4）：
   Āₜ = exp(Δₜ · A)
   B̄ₜ = (Δₜ · A)⁻¹ · (exp(Δₜ · A) - I) · (Δₜ · B)

3) 官方代码 / CUDA Kernel 实际执行（对 B̄ₜ 取一阶 Euler 近似）：
   Δₜ[d]    = softplus( dt_proj( x_proj_dt(xₜ) ) )     shape: (B, L, D)
   Bₜ[n]    = x_proj_B(xₜ)                              shape: (B, L, N)  ← 跨 D 共享
   Cₜ[n]    = x_proj_C(xₜ)                              shape: (B, L, N)  ← 跨 D 共享

   Āₜ[d, n] = exp( Δₜ[d] · A[d, n] )                    ∈ (0, 1)
   B̄ₜ[d, n] = Δₜ[d] · Bₜ[n]

   hₜ[d, n] = Āₜ[d, n] · hₜ₋₁[d, n] + B̄ₜ[d, n] · xₜ[d]
   yₜ[d]    = ∑ₙ Cₜ[n] · hₜ[d, n]   + D_skip[d] · xₜ[d]
```

**记忆管理直觉（`Δₜ` 的双刃剑）**：

```text
Δₜ → ∞  ⇒  Āₜ = exp(Δₜ · A) → 0（清空旧状态），同时 B̄ₜ·xₜ ↑（重仓写入当前 token）
Δₜ → 0  ⇒  Āₜ → 1（完整保留旧状态），          同时 B̄ₜ·xₜ → 0（跳过当前 token）
```

- **结构局限**：单个步长 `Δₜ[d]` 把遗忘与写入死耦合；写入是**纯加性叠加**，无法对单个 key 做定向擦除（GDN / KDA / GDN-2 的切入点）；`D` 个通道在 SSM 内部互不交互，只在外部 `in_proj` / `out_proj` 混合。

---

## 三、Mamba-1 Block 完整数据流

默认配置：`expand = 2`（`D = 2 · D_model`），`N = d_state = 16`，`dt_rank = ceil(D_model / 16)`。

```text
输入 u: (B, L, D_model)
  │
  ├── in_proj ──▶ 拆成两路: x (B, L, D)  和  门控分支 z (B, L, D)
  │
  ▼ (x 支路)
Depthwise Causal Conv1d (kernel=4, groups=D) + SiLU
  │   → x: (B, L, D)    [补足 1 阶 SSM 偏弱的局部建模]
  │
  ├── x_proj(x) ──▶ 一次性投影出:
  │       dt_raw (B, L, dt_rank) ──▶ dt_proj(带bias) + softplus ──▶ Δ (B, L, D)
  │       B_t    (B, L, N)
  │       C_t    (B, L, N)
  │
  ▼
Selective Scan (S6): (x, Δ, A, B_t, C_t, D_skip) ──▶ y: (B, L, D)
  │
  ▼
输出门控: y = y ⊙ SiLU(z)
  │
  ▼
out_proj ──▶ 输出: (B, L, D_model)
```

---

## 四、官方等价的纯 PyTorch 参考实现

```python
import torch

def selective_scan_ref(
    u: torch.Tensor,      # (B, L, D)  conv1d + silu 后的输入
    delta: torch.Tensor,  # (B, L, D)  softplus 后的正步长 Δₜ
    A: torch.Tensor,      # (D, N)     严格为负: A = -exp(A_log)
    B_t: torch.Tensor,    # (B, L, N)  跨 D 共享
    C_t: torch.Tensor,    # (B, L, N)  跨 D 共享
    D_skip: torch.Tensor, # (D,)       残差直连系数
):
    dtype_in = u.dtype
    # 状态更新强制升到 FP32，防止 BF16 下小步长更新被舍入吞掉
    u, delta, B_t, C_t, A = (t.float() for t in (u, delta, B_t, C_t, A))
    B_sz, L, D = u.shape
    N = A.shape[1]

    # 若显式物化这两个 (B, L, D, N) 张量，HBM 读写量会暴涨 32×
    dA = torch.exp(torch.einsum("bld,dn->bldn", delta, A))
    dB_u = torch.einsum("bld,bln,bld->bldn", delta, B_t, u)

    h = u.new_zeros((B_sz, D, N))
    ys = []
    for t in range(L):
        h = dA[:, t] * h + dB_u[:, t]                   # (B, D, N)
        ys.append(torch.einsum("bdn,bn->bd", h, C_t[:, t]))

    y = torch.stack(ys, dim=1) + u * D_skip.float()     # (B, L, D)
    return y.to(dtype_in)
```

**论文 vs 代码的两个隐藏差异**：
1. 论文写精确 ZOH，官方代码和 Kernel 对 `B̄ₜ` 直接用一阶 Euler 近似 `Δₜ · Bₜ`。
2. `Δₜ` 采用低秩瓶颈 `D → dt_rank → D` 投影，同时把时间尺度初始化塞进 `dt_proj.bias`。

---

## 五、CUDA Kernel 核心机制：SRAM 融合 + 并行扫描 + 重算

1. **避免 `(B, L, D, N)` 落盘 HBM**：Kernel 只从 HBM 读较小的 `u, Δ (B, L, D)`、`A (D, N)`、`Bₜ, Cₜ (B, L, N)`，在片上 SRAM/寄存器现算 `Āₜ` 和 `B̄ₜxₜ`。
2. **仿射结合律实现 `O(log L)` 并行扫描（Blelloch Scan）**：

```text
令 fₜ(h) = aₜ · h + bₜ,    其中 aₜ = Āₜ[d, n],  bₜ = B̄ₜ[d, n] · xₜ[d]

两步复合满足严格结合律（无需交换律）：
  (a₂, b₂) ∘ (a₁, b₁)  :=  ( a₂ · a₁ ,  a₂ · b₁ + b₂ )
```

   每 2048 个 token 为一个 block 在片上做树状并行归约，块间只传块末状态 `h`。
3. **反向重算（Recomputation）**：前向不保存每步中间状态，反向时在 SRAM 内重算，大幅节省激活显存。

---

## 六、实际训练中最关键的 4 个精度与初始化坑

| 位置 | 官方做法 | 漏掉会怎样 |
|---|---|---|
| `A_log` 与 `D_skip` | `A_log` 初值为 `log(1, 2, …, N)`，`A = -exp(A_log)`，**禁止 weight decay** | 加 WD 会使 `A_log → 0`，所有状态维塌缩为同一衰减率 `-1`，丧失多尺度记忆 |
| `dt_proj.bias` | 采样 `Δ₀ ~ LogUniform(0.001, 0.1)`，填入 `inv_softplus(Δ₀)` | 随机初始化使开局 `Δ` 过大，瞬间忘光历史，长程梯度断流 |
| 状态 `h` 精度 | Kernel 内部 `A` 与 `h` 全程 **FP32** 累加 | 若存成 BF16，慢衰减通道的微小更新（`< 0.5 ULP`）会被最近舍入吞噬导致停滞 |
| `B, C, Δ` 无归一化 | 原生未加 Norm，`softplus` 上界无约束 | 放大规模/深层易现状态幅值尖峰（后续 Mamba-2 / Jamba / GDN 均补上 RMSNorm 或 L2 Norm） |

---

## 七、现代 GPU 微架构设计与 Mamba-1 吃不满 Tensor Core 的四大死结

### 1. 现代 GPU 的物理现实（NVIDIA H100 SXM5 / B200）
- **算力极度不对称**：
  - **FP32 CUDA Core (FFMA)**：H100 `67 TFLOPS` / B200 `~80 TFLOPS`（几乎停滞）
  - **BF16 Tensor Core (WGMMA 稠密)**：H100 `989 TFLOPS`（**14.8×**）/ B200 `2,250 TFLOPS`（**~28×**）
  - **FP8 Tensor Core (WGMMA 稠密)**：H100 `1,979 TFLOPS`（**29.5×**）/ B200 `4,500 TFLOPS`（**~56×**）
  - **SFU（`exp / log / rsqrt`）**：吞吐仅约 FP32 CUDA Core 的 **1/4**。
- **内存金字塔与 Roofline 拐点（Ridge Point = 峰值算力 / HBM 带宽）**：
  - `Registers (256 KB/SM, ~1 cyc)` → `SRAM/SMEM (256 KB/SM, ~33 TB/s)` → `L2 (50 MB, ~12 TB/s)` → `HBM3 (80 GB, 3.35 TB/s)`
  - H100 上吃满 **FP32 CUDA Core** 只需 `~20 FLOPs/Byte`；吃满 **BF16 Tensor Core** 需要 **`~295 FLOPs/Byte`**（FP8 需 `~590 FLOPs/Byte`）。
- **Tensor Core 为什么快 15×–50×**：硅片上真正贵的是取指令、译码和搬运数据。Tensor Core 是硬连线固定形状矩阵乘累加器（如 Hopper `WGMMA m64nNk16`），1 条指令读入 `M·K + K·N` 个数即可爆出 `2·M·N·K` 次运算，把数据复用与控制开销平摊几十倍。

### 2. Mamba-1 塞不进 Tensor Core 的四个死结
1. **数学三维锁死（没有公共收缩维 K）**：

```text
将 Mamba-1 递推完全展开：
  yₜ[d] = ∑_{s≤t} ∑ₙ Cₜ[n] · ( ∏_{r=s+1..t} Āᵣ[d, n] ) · Bₛ[n] · (Δₛ[d] · xₛ[d])
                               └──────────┬──────────┘
                                 同时依赖 d 和 n !
```

   - 衰减带 `n` → **不能先沿 `n` 收缩算 `C @ Bᵀ`**；
   - 衰减带 `d` → **不能跨 `d` 复用 `(L×L)` 注意力矩阵**；
   - 只能逐 `(d, n)` 跑 `1×1` 逐元素扫描，算术强度仅 `~25–35 FLOPs/Byte`，死锁在 CUDA Core 顶附近。
2. **2×2 仿射矩阵 vs 硬件最小 Tile**：把 `(a₂, b₂) ∘ (a₁, b₁)` 写成 `2×2` 矩阵塞进 `16×8×16` / `64×N×16` 指令会有 **>98% 填零浪费**，且扫描各层需要跨线程 Warp Shuffle，无法形成连续 GEMM。
3. **Register File 256 KB 死锁 `N = 16`**：单线程上限 255 个 32-bit 寄存器；扫描需在片上捏住多步的 FP32 状态，`N` 扩到 64/128 立刻触发 **Register Spill（溢写 HBM）** 致性能崩盘。
4. **精度与 SFU 冲突**：长序列前缀连乘要求 **FP32**，吃不到低精度 Tensor Core；同时每 `(d, n)` 每步一次 `exp` 猛吃慢速 SFU。

---

## 八、面向高效架构的三条硬件第一性原理（通往 Mamba-2/3 与 GDN/KDA）

1. **训练看“能否改写成大块 GEMM”**：FLOPs 少不等于快；只要能凑出 `64×64` 级别的块矩阵乘（哪怕总 FLOPs 翻倍），靠 Tensor Core 的 15×–50× 红利仍能碾压纯扫描——这正是 **Mamba-2 (SSD)**（把 `Ā[d, n]` 砍成 per-head 标量 `aₜ` 解耦出 `C@Bᵀ` 和 `M@X`）、**GDN (WY)**、**KDA (DPLR)** 的共同核心。
2. **解码（Decode）看“算术强度与 HBM 带宽墙”**：Batch=1 逐 token 生成时，读整个 `Sₜ` 只做一次 rank-1 乘加（`AI ≈ 1 F/B`），100% 卡死在 HBM 带宽墙——这驱动了 **Mamba-3 的 MIMO（rank-1 变 rank-r 白嫖 Tensor Core）**、**Blackwell cuDNN 状态常驻 TMEM** 以及 **NSA / FlashMoBA 的 GQA 聚拢读 KV**。
3. **警惕非 GEMM 尾巴**：主算子上了 Tensor Core 后，`exp`、门控、Norm、下三角求逆和跨块 FP32 状态保存会迅速成为新瓶颈，架构与 Kernel 必须协同设计。

---

## 九、论文核心实验数据与消融分析（`arXiv:2312.00752`）

### 1. 合成任务：Selective Copying（表 1）与 Induction Heads（表 2）

**Selective Copying** 要求模型在随机间隔的噪声 token 中，按内容精准记住并复制关键 token：

| 外层架构（Block） | 内层序列算子 | 准确率 (%) | 关键结论 |
|---|---|---:|---|
| S4（无门控） | S4（LTI） | 18.3 | 固定卷积无法按内容过滤噪声 |
| Mamba | Hyena（LTI） | 28.4 | 只换外层门控壳、内层仍 LTI 依然失败 |
| H3 | Hyena（LTI） | 30.1 | — |
| Mamba | S4（LTI） | 56.4 | — |
| H3 | S4（LTI） | 57.0 | — |
| S4（无门控） | **S6（Selective）** | **97.0** | **决定胜负的是内层 S6 选择性机制** |
| H3 | **S6（Selective）** | **99.7** | — |
| **Mamba** | **S6（Selective）** | **99.8** | 几乎满分解决 |

- **Induction Heads（表 2，长度外推）**：仅在 **256** 长度训练，测试外推至 **1,048,576（1M tokens，4096× 训练长度）** 时 Mamba 依然保持近 100% 准确，而标准 Attention 与 Hyena / H3 在超过训练长度 2×–4× 后迅速崩盘。

### 2. 语言建模与下游 Zero-shot 常识推理（表 3，The Pile 300B tokens）

均采用 GPT-NeoX 分词器在 The Pile（300B tokens）上训练；Mamba 全面超过同参数量 Pythia 与 RWKV，并追平/反超约 2× 参数量的 Pythia 基线：

| 模型 | Pile ppl ↓ | LAMBADA ppl ↓ | LAMBADA acc ↑ | HellaSwag ↑ | PIQA ↑ | ARC-E ↑ | ARC-C ↑ | WinoGrande ↑ | **6 项平均 acc ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pythia-1.4B | 7.51 | 6.08 | 61.7 | 52.1 | 71.0 | 60.5 | 28.5 | 57.2 | **55.2** |
| **Mamba-790M** | **7.33** | **6.02** | **62.7** | **55.1** | **72.1** | **61.2** | **29.5** | 56.1 | **57.1** |
| Pythia-2.8B | 6.73 | 5.04 | 64.7 | 59.3 | 74.0 | 64.1 | 32.9 | 59.7 | **59.1** |
| RWKV-3B | — | — | — | — | — | — | — | — | **59.6** |
| **Mamba-1.4B** | **6.80** | **5.04** | **64.9** | **59.1** | **74.2** | **65.5** | **32.8** | **61.5** | **59.7** |
| Pythia-6.9B | 6.51 | 4.45 | 67.1 | 64.0 | 75.2 | 67.3 | 35.5 | 61.3 | **61.7** |
| **Mamba-2.8B** | **6.22** | **4.23** | **69.2** | **66.2** | **75.2** | **69.7** | **36.3** | **63.4** | **63.3** |

> **冷静读表（边界条件）**：
> - 表 3 里的 Pythia 是老式 GPT-NeoX 配方；在论文自己的 Chinchilla Scaling 实验中，面对现代 **Transformer++（Llama 配方：RoPE + SwiGLU + RMSNorm）**，Mamba 是在同算力下**首次追平并小幅领先**，并非凭空领先现代 Llama 两倍参数量。
> - 表 3 中 `Mamba-790M` 的 6 项均值列原文印为 `57.1`（按 6 列算术平均约 `56.45`）。
> - 纯固定大小状态在精确多跳检索 / 大海捞针上仍有容量天花板，这是后续 3:1 混合架构与 Delta Rule（GDN / KDA）兴起的直接背景。

### 3. 核心消融实验（370M 规模）

**① 状态维度 `N` 缩放消融（表 8）**：参数仅增 `~1.2%`，困惑度一路暴降 `1.02`！

| 状态维度 `N` | 参数量 (M) | 语言模型困惑度 (ppl ↓) | 工程启示 |
|---:|---:|---:|---|
| `N = 1` | 367.1 | 9.73 | 退化成标量门控 RNN |
| `N = 2` | 367.4 | 9.40 | 仅增 0.3M 参数即降 0.33 ppl |
| `N = 4` | 368.0 | 9.09 | 收益持续 |
| `N = 8` | 369.1 | 8.84 | 收益持续 |
| **`N = 16`** | **371.5** | **8.71** | **几乎免费涨能力，但被寄存器上限死锁在 16 → 倒逼 Mamba-2 上 Tensor Core 扩到 64–128** |

**② 选择性参数消融（表 7：`Δ` vs `B` vs `C`）**：
- 仅让 **`Δ`** 随输入变化（`B, C` 保持静态）就拿到最大单步收益（ppl = **9.81**），印证 `Δ` 作为自适应遗忘/写入门的核心地位；
- **`Δ, B, C` 全部选择性**产生明显协同收益，ppl 进一步降到 **8.71**。

**③ `A` 矩阵初始化消融（表 6：实数 vs 复数）**：
- 更简单的纯实数对角初始化 **`S4D-Real`**（`A_n = -(n+1)`）达到 **8.71** ppl，反而显著好于复数 **`S4D-Lin`**（`~8.85–9.16`），且省去复数算子开销。

### 4. 硬件效率与吞吐基准（图 8，NVIDIA A100 80GB）

- **前向 + 反向算子速度**：A100 上序列长度超过 **2K** 后，硬件感知 Selective Scan 开始反超当时高度优化的 **FlashAttention-2**，且保持线性内存与时间扩展。
- **自回归解码吞吐**：摆脱 KV Cache 显存墙后可开更大 Batch Size，解码吞吐最高达到同规模 Transformer 的 **5×**；**Mamba-6.9B** 的推理吞吐甚至高于小它 5 倍的 **Transformer-1.3B**。
- **放到 H100 / B200 视角的补注**：图 8 是在 A100 上对比 FlashAttention-2；到了 Hopper / Blackwell 时代，Tensor Core 算力相对 CUDA Core 暴涨至 15×–56×，Mamba-1 吃不满 Tensor Core 的劣势被急剧放大，直接推动了半年后的 Mamba-2 重构。

