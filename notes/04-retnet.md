# RetNet 完整精读笔记：三形态分块先驱、GroupNorm 防溢出与 Mamba-2 血缘对照

> 参考论文：*Retentive Network: A Successor to Transformer for Large Language Models*（Sun et al., Microsoft Research & Tsinghua, 2023.07, `arXiv:2307.08621`）

---

## 一、历史坐标：为什么要在 Mamba-2 之后回头看 RetNet？

RetNet 发表在 **2023 年 7 月**（比 Mamba-1 早 5 个月，比 Mamba-2 早 10 个月），目标直指序列建模的“不可能三角”：**① 并行训练（吃满 Tensor Core）+ ② `O(1)` 常数显存推理 + ③ 强语言建模性能**。

把它放到我们刚学完的 Mamba-2 和即将展开的 GDN/KDA 旁边，会立刻看穿整条现代线性注意力主线的血缘：

```text
RetNet  (2023.07):  Sₜ =  γ_h                 · Sₜ₋₁ + Kₜᵀ · Vₜ      [静态固定标量 γ_h + xPos 复数旋转]
Mamba-1 (2023.12):  hₜ =  exp(Δₜ(xₜ)·A[d,n])  ⊙ hₜ₋₁ + Δₜ·Bₜ·xₜ      [输入依赖逐元素衰减，但吃不满 Tensor Core]
Mamba-2 (2024.05):  Hₜ =  aₜ(xₜ)              · Hₜ₋₁ + Bₜ ⊗ Xₜ       [输入依赖标量 aₜ(xₜ) + Chunkwise GEMM]
GDN     (2024.12):  Sₜ =  αₜ·(I - βₜ·kₜkₜᵀ)   · Sₜ₋₁ + βₜ·kₜvₜᵀ      [输入依赖标量衰减 + Delta Rule 定向擦写]
```

**一句话定位**：**RetNet 就是“静态固定标量衰减 `γ_h` + xPos 旋转位置编码”版的 Mamba-2**，也是整个领域最早把 **Chunkwise 分块并行 + GroupNorm 稳训练 + Swish 门控** 完整跑通到 6.7B 大模型预训练的奠基工作。

---

## 二、核心机制：Retention 的三种等价计算形态

设输入 `X ∈ ℝ^(L×d)`，单个 head 先做线性投影并给 `Q, K` 施加类似 RoPE / xPos 的复数旋转位置编码 `Θₙ = e^(i·n·θ)`（因为 `Θₙ · Θ̄ₘ = e^(i·(n-m)·θ)` 只依赖相对位置 `n - m`，因此并行、递推、分块三种形态在数学上**严格等价**）：

```text
投影与旋转位置编码：
  Q = (X · W_Q) ⊙ Θ,    K = (X · W_K) ⊙ Θ̄,    V = X · W_V

1) Parallel 并行态（短序列训练，O(L²·d)，全吃 Tensor Core）：
   D[n, m]      = γ^(n - m)   (若 n ≥ m),   否则 0
   Retention(X) = ( Q · Kᵀ ⊙ D ) · V

2) Recurrent 递推态（推理 Decode，每步 O(1)，无 KV Cache）：
   Sₙ = γ · Sₙ₋₁ + Kₙᵀ · Vₙ             ∈ ℝ^(d_k × d_v)
   oₙ = Qₙ · Sₙ                         ∈ ℝ^(d_v)

3) Chunkwise 分块递推态（长序列训练，块长 B，复杂度 O(L·(B + d))，吃满 Tensor Core）：
   第 i 块内部输出：Inner[i] = ( Q[i] · K[i]ᵀ ⊙ D_chunk ) · V[i]
   块间状态递推：    R[i]     = K[i]ᵀ · ( V[i] ⊙ ζ ) + γᴮ · R[i-1],    ζ[j] = γ^(B - 1 - j)
   历史状态读出：    Cross[i] = ( Q[i] · R[i-1] ) ⊙ ξ,                 ξ[j] = γ^(j + 1)
   合并总输出：      O[i]     = Inner[i] + Cross[i]
```

> **对照 Mamba-2 的 Chunkwise SSD**：两者在分块流水线上几乎 1:1 同构——区别仅在于 RetNet 的 `D_chunk, ζ, ξ` 全是**静态常数张量**（直接预计算，无需每步算 `segsum(A)`），代价是失去了按内容动态遗忘的能力。

---

## 三、Multi-Scale Retention（MSR）Block 与三大工程技巧

### 1. 多尺度固定衰减 `γ_h`
如果所有头共用同一个 `γ`，模型要么只能看局部、要么全糊成全局平均。RetNet 给每个头 `h` 分配几何分布的不同固定衰减率（跨层共享同一组多尺度谱）：

```text
γ = 1 - 2^(-5 - arange(0, h))     ∈ [1 - 2⁻⁵,  1 - 2⁻⁽⁴⁺ʰ⁾]
```

以 `h = 8` 头为例：最快的头 `γ₀ = 1 - 1/32 = 0.96875`（半衰期约 22 token，专注局部语法），最慢的头 `γ₇ = 1 - 1/4096 ≈ 0.99976`（半衰期约 2,840 token，保存长程主题）。

### 2. 为什么必须用 `GroupNorm`？（含尺度不变防溢出绝招！）
去掉 Softmax 后，慢衰减头（`γ ≈ 0.9998`）累加数千步后的数值幅值/方差会比快衰减头大几十倍：
- **用普通 LayerNorm 会崩**：所有头拼在一起做全局归一化，大方差的慢头会把快头信号彻底淹没；
- **改用 `GroupNorm(num_groups = h)`**：每个头独立归一化，天然平衡不同时间尺度的方差差异（同时按头独立归一化，完美兼容 **TP 张量并行**，零跨卡通信！）；
- **无损数值稳定技巧**：利用 `GroupNorm(α · head_h) ≡ GroupNorm(head_h)` 对任意正缩放 `α` 严格不变的性质，训练时直接对 `D` 和跨块状态 `R[i]` 做行和/范数缩放（`D̃[n, m] = D[n, m] / √(∑_k D[n, k])`），在不改变任何数学输出和梯度的前提下，把 BF16/FP16 中间激活死死压在 `O(1)` 范围，根治溢出！

### 3. 完整 RetNet 层结构（MSR + Swish Gate + 标准 FFN）
RetNet 保留了标准 Transformer 的双子层骨架（用 MSR 替换 MHA，后接标准 SwiGLU FFN），并建议采用较大的头维 `d_head = 256`（且 `d_v = 2 · d_k`）：

```text
输入 X: (B, L, d_model)
  ├── 分支 1（多尺度 Retention）：各头独立算 Retention_h(X) ──▶ Concat ──▶ GroupNorm(h 组) ──▶ Y
  ├── 分支 2（非线性的 Swish 门）：Swish( X · W_G )
  ▼
MSR(X) = ( Swish(X · W_G) ⊙ Y ) · W_O
  ▼
残差连接 + LayerNorm + 标准 FFN (SwiGLU) ──▶ 输出
```

---

## 四、纯 PyTorch 极简参考实现（Parallel vs Chunkwise 对拍）

```python
import torch

def build_decay_mask(seq_len: int, gamma: float, device, dtype):
    idx = torch.arange(seq_len, device=device)
    diff = idx[:, None] - idx[None, :]
    mask = torch.where(diff >= 0, gamma ** diff.clamp(min=0).float(), 0.0)
    # 利用 GroupNorm 尺度不变性做行和缩放，防止长块幅值过大
    mask = mask / mask.sum(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    return mask.to(dtype)

def retention_chunkwise(Q, K, V, gamma: float, chunk_size: int = 64):
    """Q, K: (B, L, d_k) 已施加 xPos 旋转; V: (B, L, d_v)"""
    B_sz, L, d_k = Q.shape
    d_v = V.shape[-1]
    assert L % chunk_size == 0
    num_chunks = L // chunk_size
    Qc = Q.view(B_sz, num_chunks, chunk_size, d_k)
    Kc = K.view(B_sz, num_chunks, chunk_size, d_k)
    Vc = V.view(B_sz, num_chunks, chunk_size, d_v)

    idx = torch.arange(chunk_size, device=Q.device, dtype=torch.float32)
    diff = idx[:, None] - idx[None, :]
    D_chunk = torch.where(diff >= 0, gamma ** diff.clamp(min=0), 0.0).to(Q.dtype)
    zeta = (gamma ** (chunk_size - 1 - idx)).to(Q.dtype)     # 衰减到块尾
    xi = (gamma ** (idx + 1)).to(Q.dtype)                    # 从块初衰减到块内位置
    gamma_chunk = gamma ** chunk_size

    # 跨块状态强制用 FP32 累积防精度漂移
    state = Q.new_zeros((B_sz, d_k, d_v), dtype=torch.float32)
    outs = []
    for c in range(num_chunks):
        q, k, v = Qc[:, c], Kc[:, c], Vc[:, c]
        inner = (torch.einsum("bqd,bkd->bqk", q, k) * D_chunk) @ v        # Tensor Core
        cross = torch.einsum("bqd,bdv->bqv", q, state.to(Q.dtype)) * xi[None, :, None]
        outs.append(inner + cross)
        # 更新块末状态 R[c]
        v_decayed = v * zeta[None, :, None]
        state = gamma_chunk * state + torch.einsum("bkd,bkv->bdv", k, v_decayed).float()

    return torch.cat(outs, dim=1)
```

---

## 五、原论文核心实验数据（`arXiv:2307.08621`）

### 1. 6.7B 模型下游 7 项任务评测（Table 3，100B tokens 预训练）

| 评测设定 | 模型（6.7B） | HS | BoolQ | COPA | PIQA | Winograd | Winogrande | StoryCloze | **7 项平均 ↑** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Zero-Shot** | Transformer | 55.9 | 62.0 | 69.0 | 74.6 | 69.5 | 56.5 | 75.0 | **66.07** |
| | **RetNet** | **60.7** | **62.2** | **77.0** | **75.4** | **77.2** | **58.1** | **76.0** | **69.51** |
| **4-Shot** | Transformer | 55.8 | 58.7 | 71.0 | 75.0 | 71.9 | 57.3 | 75.4 | **66.44** |
| | **RetNet** | **60.5** | **60.1** | **78.0** | **76.0** | **77.9** | **59.9** | **75.9** | **69.76** |

*(注：Scaling 曲线在 1.3B / 2.7B / 6.7B 上均显示，参数量超过 ~2B 后 RetNet 验证集困惑度开始反超同配置 Transformer。)*

### 2. 架构消融实验（Table 6，In-domain 困惑度 ppl ↓）

| 消融配置 | In-domain PPL ↓ | 变化 | 工程启示 |
|---|---:|---:|---|
| **RetNet 完整基线** | **26.05** | — | — |
| 去掉 `GroupNorm` | 27.54 | `+1.49` | 多尺度头方差差异极大，必须按头独立归一化 |
| 缩小头维 `d_head`（`< 256`） | 27.68 | `+1.63` | 线性状态容量 `d_k × d_v` 直接随头维平方增长，大头维收益显著 |
| 去掉 `Swish Gate` | 27.84 | `+1.79` | 去掉 Softmax 后整体偏线性，必须靠外接门控补足非线性表达 |
| 去掉 `γ` 衰减或去掉多尺度 `γ` | 显著恶化 | — | 无衰减或单一衰减率无法兼顾局部与长程 |

### 3. 训练与推理效率基准（7B 模型，8K 序列）
- **推理阶段**：相比带 KV Cache 的 Transformer，解码吞吐提升 **8.4×**，显存占用降低 **70%**，延迟大幅下降且不随上下文长度恶化。
- **训练阶段**：相比标准 Transformer 节省显存 **25%–50%**、最高提速约 **7×**（在长序列下逼近并反超 FlashAttention）。

---

## 六、RetNet 的核心短板（为什么很快被 Mamba / GLA / GDN 接棒？）

1. **最大硬伤：静态固定衰减 `γ_h`（Data-Independent）**  
   衰减完全只看相对位置距离 `n - m`，不看 token 内容。遇到噪声填充词无法像 Mamba 那样把 `Δ → 0` 跳过，遇到话题切换也没法主动清零旧记忆——因此在 Selective Copying、长距离检索与复杂推理上明显弱于动态门控模型（GLA / Mamba-2 / GDN）。
2. **纯加性写入，无定向擦除**  
   状态更新仍是 `Sₜ = γ·Sₜ₋₁ + KₜᵀVₜ`，与 Mamba-2 一样存在旧键值对互相干扰的“白板写糊”问题（直到 DeltaNet / GDN 引入 Delta Rule 才解决）。
3. **最大记忆半衰期被头数硬编码锁死**  
   `γ_max = 1 - 2^(-4 - h)` 在设计时就写死了最长有效窗口；当上下文扩展到 128K–1M 时，静态指数衰减早已把远端信息抹平，超长外推能力受限。
