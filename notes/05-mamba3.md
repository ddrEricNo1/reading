# Mamba-3 完整精读笔记：对照 Mamba-2 的三大短板与 Inference-First 重构

> 参考论文：*Mamba-3: Improved Sequence Modeling using State Space Principles*（Lahoti, Li, Chen, Wang, Bick, Kolter, Dao, Gu, 2026.03, `arXiv:2603.15569`）

---

## 一、核心视角切换：从 Mamba-2（Training-First）到 Mamba-3（Inference-First）

Mamba-2 已经通过 SSD 彻底解决了“训练期吃满 Tensor Core”的问题，但在真实推理与复杂算法任务中暴露了三大短板。Mamba-3 回到**连续状态空间第一性原理**，做了三次极其精准的外科手术：

| 维度 | Mamba-2 的核心问题 | Mamba-3 的针对性改进 | 实测收益 |
|---|---|---|---|
| **1. 离散化精度与局部建模** | 沿用 1 阶 Euler 近似，动态刻画较粗糙，必须额外外挂 `short conv1d` 补局部建模 | **广义指数梯形离散化（Exponential-Trapezoidal）**：引入数据依赖插值门 `λₜ ∈ [0, 1]` 融合 `t-1` 与 `t` 两拍输入 | 内生自带**数据依赖 2-tap 局部卷积**，**省掉独立 `Conv1d`**；状态减半也能打平 Mamba-2 困惑度 |
| **2. 状态追踪能力缺失** | 衰减 `aₜ ∈ (0, 1)` 为正实数标量，特征值只能单调缩水，**Parity / 模运算 / 群状态翻转几乎归零** | **复数状态空间 + 数据依赖 RoPE 等价变换**：把动态旋转角吸收进 `Bₜ, Cₜ`，底层仍跑纯实数 Tensor Core Kernel | **Parity 奇偶校验达 100%**，零复数算子额外开销，算法推理大幅跃升 |
| **3. Decode 算术强度过低** | Batch=1 解码读一遍 `Hₜ ∈ ℝ^(N×P)` 只做 1 次 **rank-1 外积**（SISO，AI `≈ 1 F/B`），HBM 带宽卡死、算力 99% 空转 | **MIMO（Multi-Input, Multi-Output，秩 `R=4`）**：保持状态尺寸 `N×P` 完全不变，把单步更新从 rank-1 升为 **rank-R 矩阵乘** | 在**几乎不增加解码延迟**的前提下白嫖闲置算力，1.5B 下游准确率再涨 **+1.2 pt** |

---

## 二、三大改进的精确公式与工程机制

### 1. 广义指数梯形离散化（Exponential-Trapezoidal）
Mamba-2 的 Euler 离散化只取时间区间 `[t-1, t]` 的右端点；Mamba-3 用 2 阶广义梯形法则，通过可学习门控 `λₜ = σ(uₜ) ∈ [0, 1]` 动态插值区间两端：

```text
状态更新方程：
  hₜ = αₜ · hₜ₋₁  +  βₜ · (Bₜ₋₁ xₜ₋₁)  +  γₜ · (Bₜ xₜ)

系数定义：
  αₜ = exp( Δₜ · Aₜ )
  βₜ = (1 - λₜ) · Δₜ · exp( Δₜ · Aₜ )       ← 上一拍输入（衰减传播到 t）
  γₜ = λₜ · Δₜ                               ← 当前拍输入

两个特例：
  • λₜ = 1   ⇒  βₜ = 0，严格退回 Mamba-2 的 1 阶 Euler 更新
  • λₜ = 1/2 ⇒  经典 2 阶梯形积分法则
```

令状态输入 `vₜ = Bₜ xₜ`，可以看到梯形离散化等价于先对 `vₜ` 做了一次**数据依赖的 2-tap 局部卷积** `βₜ·vₜ₋₁ + γₜ·vₜ`，再送进标准线性递推——从而**无需外挂独立 `short conv1d`**，且能无缝对接 Chunkwise SSD 并行训练。

### 2. 复数状态更新与“数据依赖 RoPE”等价技巧
为了解决正实数衰减无法翻转/旋转状态的问题，Mamba-3 引入复数状态转移 `αₜ · exp(i·θₜ)`（幅度衰减 + 输入依赖旋转角 `θₜ(xₜ)`），但并不直接跑昂贵的复数矩阵乘：

```text
原始复数递推：
  Hₜ = αₜ · exp(i · θₜ) · Hₜ₋₁  +  Bₜ ⊗ Xₜ

令累积旋转相位 Φₜ = ∑_{r=1..t} θᵣ，做变量替换 H̃ₜ := exp(-i · Φₜ) · Hₜ：
  H̃ₜ = αₜ · H̃ₜ₋₁  +  [ exp(-i · Φₜ) · Bₜ ] ⊗ Xₜ      ← 旋转相位恰好抵消，回到实数标量衰减！
  Yₜ = Re( [ exp(+i · Φₜ) · Cₜ ]ᵀ · H̃ₜ )
```

**工程精妙之处**：把状态维 `N` 两两配对成 `N/2` 个二维平面，只需在进入标准实数 SSD 之前，对 `Bₜ` 施加 `-Φₜ` 的 2D 旋转、对 `Cₜ` 施加 `+Φₜ` 的 2D 旋转——本质上就是给 `B, C` 加上了**数据依赖版 RoPE（Data-Dependent RoPE）**！
- **硬件零妥协**：核心递推仍然是纯实数标量衰减，100% 吃满实数 Tensor Core（BF16/FP8）；
- **状态追踪突破**：任意两步 `(s, t)` 之间的相对旋转角为 `Φₜ - Φₛ = ∑_{r=s+1..t} θᵣ(xᵣ)`，模型只需学会“遇到 `1` 转 `π`（翻转符号 `-1`）、遇到 `0` 转 `0`”，即可精确追踪奇偶性与模运算状态。

### 3. MIMO（Multi-Input, Multi-Output，秩 `R`）
对照我们在 Mamba-1 笔记里建立的 **Roofline 硬件第一性原理**：Decode 阶段读状态 `Hₜ ∈ ℝ^(N×P)` 严重受限于 HBM 带宽，算力高度闲置。Mamba-3 利用这一点，在**状态显存大小完全不变**的前提下，把单步输入/输出扩展出 `R` 个并发通道（典型 `R = 4`）：

```text
Mamba-2 (SISO, R = 1)：
  Hₜ = αₜ · Hₜ₋₁  +  bₜ(N×1) @ xₜ(1×P)               [rank-1 外积，AI ≈ 1 F/B]
  yₜ = cₜ(N×1)ᵀ @ Hₜ(N×P)

Mamba-3 (MIMO, R = 4)：
  Hₜ = αₜ · Hₜ₋₁  +  Bₜ(N×R) @ Xₜ(R×P)               [rank-R 矩阵乘，AI 翻 R 倍，状态尺寸仍为 N×P！]
  yₜ = reduce_R( Cₜ(N×R)ᵀ @ Hₜ(N×P) )                [读出 R 路并汇聚回 ℝᴾ]
```

因为即便 `R = 4`，Decode 的算术强度仍远低于 H100 `295 F/B` 的带宽拐点，所以**解码墙钟延迟几乎不增加**，相当于“免费把空转的算力换成了更强的非线性与记忆写入表达力”。

---

## 三、极简 PyTorch 参考实现（复数旋转等价 + 梯形 + MIMO）

```python
import torch

def apply_rotary(x: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """将数据依赖累积相位 phi (B, L, H, N//2) 作为 2D 旋转作用到 x (B, L, H, N, R)"""
    x1, x2 = x[..., 0::2, :], x[..., 1::2, :]
    c, s = torch.cos(phi).unsqueeze(-1), torch.sin(phi).unsqueeze(-1)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack([out1, out2], dim=-2).flatten(-3, -2)

def mamba3_recurrent_ref(X, B_t, C_t, dt, A, lam, theta):
    """
    X:     (B, L, H, P, R)   MIMO 输入 (SISO 时 R=1)
    B_t:   (B, L, H, N, R)   输入矩阵
    C_t:   (B, L, H, N, R)   输出矩阵
    dt:    (B, L, H)         正步长 Δₜ
    A:     (H,)              负对数衰减底数
    lam:   (B, L, H)         梯形插值门 λₜ ∈ (0, 1)
    theta: (B, L, H, N//2)   输入依赖旋转步长 θₜ(xₜ)
    """
    dtype_in = X.dtype
    X, B_t, C_t, dt, A, lam, theta = [t.float() for t in (X, B_t, C_t, dt, A, lam, theta)]
    B_sz, L, H, P, R = X.shape
    N = B_t.shape[3]

    # 1) 数据依赖 RoPE：将复数相位累积并吸收进 B, C（递推内核保持纯实数！）
    phi = torch.cumsum(theta, dim=1)                   # (B, L, H, N//2)
    B_rot = apply_rotary(B_t, -phi)
    C_rot = apply_rotary(C_t, +phi)

    # 2) 广义指数梯形系数
    alpha = torch.exp(dt * A[None, None, :])           # (B, L, H)
    beta = (1.0 - lam) * dt * alpha
    gamma = lam * dt

    # 3) MIMO 逐 token 递推（状态 H 始终固定为 N×P，强制 FP32 累加）
    state = X.new_zeros((B_sz, H, N, P))
    prev_bx = X.new_zeros((B_sz, H, N, P))
    ys = []
    for t in range(L):
        cur_bx = torch.einsum("bhnr,bhpr->bhnp", B_rot[:, t], X[:, t])   # rank-R 更新
        state = (
            alpha[:, t, :, None, None] * state
            + beta[:, t, :, None, None] * prev_bx
            + gamma[:, t, :, None, None] * cur_bx
        )
        prev_bx = cur_bx
        # 读出 R 路并汇聚
        y_t = torch.einsum("bhnr,bhnp->bhp", C_rot[:, t], state)
        ys.append(y_t)

    return torch.stack(ys, dim=1).to(dtype_in)
```

---

## 四、原论文核心实验数据（`arXiv:2603.15569`）

### 1. 1.5B 规模语言建模与下游评测（100B tokens 预训练）

| 架构 | 变体 | 相对 GDN 的下游平均准确率变化 | 核心结论 |
|---|---|---:|---|
| Transformer | 标准基线 | 较 Mamba-3 MIMO 低 **~2.2 pt** | — |
| Mamba-2 | 标准基线 | 较 Mamba-3 MIMO 低 **~1.9 pt** | — |
| Gated DeltaNet (GDN) | 上一代最强线性递推 | `0.0 pt`（基准） | — |
| **Mamba-3** | **SISO** | **+0.6 pt** | 仅靠梯形离散 + 复数旋转即反超 GDN |
| **Mamba-3** | **MIMO (`R=4`)** | **+1.8 pt**（比 SISO 再涨 **+1.2 pt**） | 白嫖 Decode 闲置算力，大幅拉开差距 |

### 2. 状态压缩效率（State-Size Scaling）
- **状态减半不掉点**：Mamba-3 用 **一半的状态维度（如 `N = 64`）** 就能达到 Mamba-2（`N = 128`）同等甚至更好的语言建模困惑度，直接砍半推理状态显存与 HBM 读带宽！

### 3. 状态追踪（State Tracking / Parity）
- Mamba-2 在奇偶校验（Parity）等经典状态追踪任务上准确率近乎随机；Mamba-3 借助复数旋转直接达到 **100% 准确**，全面补齐实数 SSM 的理论表达盲区。

### 4. 推理延迟（Custom Triton / CuTe Kernel，BF16，`N = 128`）
- Mamba-3 SISO 的解码延迟**低于或持平** Mamba-2 与 Gated DeltaNet，同时生成质量严格占优；MIMO 在增加计算密度的同时仍保持极低解码延迟。

---

## 五、Mamba-3 的边界与向 DeltaNet / GDN 主线的衔接

把 **Mamba-1 → Mamba-2 → Mamba-3** 看完整，会发现一条极其清晰的边界：
- **SSM 派（Mamba 系列）** 走到了极致：高阶连续离散化（梯形）+ 复数旋转（状态追踪）+ MIMO（吃满 Decode 带宽墙下的算力）；
- **但它依然没有采用 Delta Rule 的“先查旧值、算误差、再定向擦除覆盖”机制**——状态写入仍然是加性累加（`αₜ·Hₜ₋₁ + ΔWₜ`）。
- 接下来进入 **GDN → KDA → GDN-2（以及 KDA+）** 这条快权重主线时，你会看到另一套完全不同但高度互补的思路：**把状态矩阵 `Sₜ` 当成在线梯度下降的键值内存表，专门解决“精准定向擦除与写入干扰”**！
