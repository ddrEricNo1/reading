# Mamba-2 完整精读笔记：对照 Mamba-1 的五大手术、SSD 对偶与分块矩阵乘

> 参考论文：*Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*（Tri Dao & Albert Gu, 2024.05, `arXiv:2405.21060`）  
> 伴随混合架构研究：*An Empirical Study of Mamba-based Language Models*（`arXiv:2406.07887`）

---

## 一、逐项对比：Mamba-1 的五大问题，Mamba-2 如何解决？

Mamba-2 是一次彻底面向**现代 GPU Tensor Core** 与 **大规模分布式训练（TP / CP）** 的架构重构：

| 维度 | Mamba-1 的核心痛点 | Mamba-2 的针对性解法 | 实际收益 |
|---|---|---|---|
| **1. 状态转移矩阵 `A` 与硬件算子** | `A: (D, N)` 逐元素独立，三维锁死无法凑 GEMM，被迫跑 CUDA Core 并行扫描 | **把 `A` 收缩为 per-head 标量 `aₜ`**（Scalar-Identity），引入 **Multi-Head SSM**（头数 `H`、头维 `P = 64`），改走分块矩阵乘 | **直接吃满 Tensor Core，算子提速 2×–8×** |
| **2. 状态维度 `N` 与记忆容量** | 受 256 KB 寄存器容量死锁在 `N = 16`，多查询关联回忆（MQAR）容量受限 | 摆脱寄存器逐 token 扫描，**免费将 `N` 扩大到 `64 / 128 / 256`** | 参数几乎不变，MQAR 与语言建模明显提升 |
| **3. 分布式张量并行（TP）** | 顺序投影：`x → conv1d → x_proj(Δ, B, C)`，TP 切分需额外同步（2 次 AllReduce） | **Parallel Projection 块设计**：`in_proj` **一次性并行投影 `[z, x, B, C, Δ]`**，与 Attention 的 `QKV` 完全同构 | Megatron TP 切分每层仅在 `out_proj` 做 **1 次 AllReduce** |
| **4. 多头分组与上下文并行（CP）** | `B, C` 强行跨全部 `D` 通道共享，缺少多头弹性；长文跨卡扫描难切 | 引入 **`ngroups` 分组（类似 MQA/GQA）**；分块边界只传极小状态 `H ∈ ℝ^(H×N×P)` | 天然支持常数级通信 **Context Parallelism** |
| **5. 大规模训练稳定性** | `B, C, Δ` 无归一化，放大规模/深层易现状态幅值尖峰 | 受 NormFormer 启发，在 `out_proj` 前加入 **Group RMSNorm（`RMSNormGated`）** | 稳住大尺度训练，且按 group 独立归一化**零 TP 通信** |

---

## 二、单步递推公式与 Block 结构对比（Mamba-1 → Mamba-2）

### 1. 递推公式的精确变化
把内部维度 `D = H · P` 拆成 `H` 个头（典型 `P = 64`，`N = 128`），每个头 `h ∈ [1..H]` 维护自己的快权重矩阵 `Hₜ[h] ∈ ℝ^(N×P)`：

```text
Mamba-1（SISO，逐 (d, n) 衰减）：
  Āₜ[d, n] = exp( Δₜ[d] · A[d, n] )                   shape: (B, L, D, N)
  hₜ[d, n] = Āₜ[d, n] · hₜ₋₁[d, n] + Δₜ[d] · Bₜ[n] · xₜ[d]

Mamba-2（Multi-Head SSM，每头 1 个标量衰减）：
  aₜ[h]    = exp( Δₜ[h] · A[h] )                      shape: (B, L, H)   ← 从 D×N 砍成 H!
  Hₜ[h]    = aₜ[h] · Hₜ₋₁[h] + Bₜ[g(h)] ⊗ (Δₜ[h] · Xₜ[h])    ∈ ℝ^(N×P)
  Yₜ[h]    = Hₜ[h]ᵀ · Cₜ[g(h)] + D_skip[h] · Xₜ[h]           ∈ ℝᴾ
  （g(h) 表示 B, C 按 ngroups 分组共享，类似 GQA；ngroups = 1 即 MQA）
```

### 2. Block 数据流变化：从“串行链”变成“类 Attention 并行投影”

```text
Mamba-1（串行，TP 难切）：
  u ──▶ in_proj ──▶ [z, x] ──▶ conv1d(x) ──▶ x_proj(x) ──▶ [Δ, B, C] ──▶ S6 ──▶ ⊙SiLU(z) ──▶ out_proj

Mamba-2（并行投影，直接复用 Megatron TP）：
  u ──▶ 一次大 in_proj ──▶ 同时切出 [ z,  x,  B,  C,  dt ]   ← 像 QKV 投影一样直接按头列切分！
                                      │   │   │   │
                                      └───┴───┘   │
                                   Conv1d + SiLU  └──▶ softplus ──▶ Δ (B, L, H)
                                          │
                                          ▼
                               Chunkwise SSD (Tensor Core) ──▶ y (B, L, H, P)
                                          │
                                          ▼
                         Group RMSNorm( y ⊙ SiLU(z) )   ← 按 group 局部归一化，零跨卡通信
                                          │
                                          ▼
                                      out_proj (行切分 + 仅 1 次 AllReduce)
```

---

## 三、核心数学突破：SSD 对偶与 Chunkwise 四步矩阵分解

### 1. SSD（Structured State Space Duality）对偶证明
一旦衰减系数从 `Āₜ[d, n]` 收缩成 head 级标量 `aₜ ∈ (0, 1)`，展开递推后 `aᵣ` 彻底脱离了 `d` 和 `n`：

```text
递推形式（SSM 视角，O(L·N·P) 算力，O(N·P) 常数状态，Decode 最优）：
  Hₜ = aₜ · Hₜ₋₁ + Bₜ ⊗ Xₜ
  Yₜ = Hₜᵀ · Cₜ

完全展开（注意力视角，O(L²·N) 算力，全走 GEMM，块内训练最优）：
  Yₜ = ∑_{s≤t} ( ∏_{r=s+1..t} aᵣ ) · ( Cₜᵀ · Bₛ ) · Xₛ
     = ∑_{s≤t}       L[t, s]       · ( Cₜᵀ · Bₛ ) · Xₛ

矩阵形式：
  Y  = ( L ⊙ (C · Bᵀ) ) · X,    其中 L[t, s] = ∏_{r=s+1..t} aᵣ（下三角 1-半可分矩阵）
```

令 `C ↔ Q`、`B ↔ K`、`X ↔ V`：**标量衰减 SSM 在数学上严格等价于“去掉 Softmax、换上因果衰减掩码 `L` 的线性注意力”！**

### 2. Chunkwise SSD 四步分解（兼得线性复杂度与 Tensor Core 算力）
把长度 `L` 按块大小 `Q = 64` 切成 `L / Q` 个块。因为下三角矩阵 `M = L ⊙ (C·Bᵀ)` 的**所有严格非对角块的秩都不超过 `N`**，总输出可以精确拆成 `Y = Y_diag + Y_off`：

```text
Step 1 [Tensor Core GEMM]  块内对角输出（设块初状态为 0，各块完全并行）：
  Y_diag[c] = ( L_chunk[c] ⊙ (C[c] @ B[c]ᵀ) ) @ X[c]

Step 2 [Tensor Core GEMM]  块内压出局部块末状态（把块内 64 token 衰减到块尾）：
  H_local[c] = B[c]ᵀ @ ( decay_to_end[c] ⊙ X[c] )            ∈ ℝ^(N×P)

Step 3 [超短标量递推]       块间状态接力（序列长度缩小 64×，耗时几乎可忽略）：
  H_prev[c] = a_chunk[c-1] · H_prev[c-1] + H_local[c-1]

Step 4 [Tensor Core GEMM]  历史状态广播读出到块内全部 token 并合并：
  Y_off[c] = ( decay_from_start[c] ⊙ C[c] ) @ H_prev[c]
  Y[c]     = Y_diag[c] + Y_off[c]
```

四步里 **3 步全是大块 Tensor Core 矩阵乘法**，总复杂度仅 **`O(L · (Q + N) · P)`**（线性随 `L` 增长，同时算术强度直冲 Tensor Core 顶）。

---

## 四、官方 Listing 1 极简 PyTorch 实现与 `segsum` 精度防线

原论文 Listing 1 的 `ssd_minimal_discrete` 不到 30 行（输入 `X` 已预先乘好 `Δ`，`A` 为对数衰减 `Δₜ·A[h] < 0`）：

```python
import torch
import torch.nn.functional as F
from einops import rearrange

def segsum(x: torch.Tensor) -> torch.Tensor:
    """稳定计算下三角区间对数和 L_log[t, s] = ∑_{r=s+1..t} x[r]（避免 exp 下溢除零）"""
    T = x.size(-1)
    x_cumsum = torch.cumsum(x, dim=-1)
    x_segsum = x_cumsum[..., :, None] - x_cumsum[..., None, :]
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
    return x_segsum.masked_fill(~mask, -torch.inf)

def ssd_minimal_discrete(X, A, B, C, block_len=64, initial_states=None):
    # 按 block_len=64 切块: (b, c*l, ...) -> (b, c, l, ...)
    X, A, B, C = [rearrange(t, "b (c l) ... -> b c l ...", l=block_len) for t in (X, A, B, C)]
    A = rearrange(A, "b c l h -> b h c l")
    A_cumsum = torch.cumsum(A, dim=-1)                       # 工程上强制 FP32 累加

    # Step 1: 块内对角输出 Y_diag
    L = torch.exp(segsum(A))                                 # (b, h, c, l, l)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, L, X)

    # Step 2: 块内压出局部块末状态 H_local
    decay_to_end = torch.exp(A_cumsum[..., -1:] - A_cumsum)  # (b, h, c, l)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_to_end, X)

    # Step 3: 块间超短标量递推（长度仅 L / 64）
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, :1])
    states = torch.cat([initial_states, states], dim=1)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[..., -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    # Step 4: 历史状态广播读出 Y_off，合并输出
    state_decay_out = torch.exp(A_cumsum)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, state_decay_out)

    Y = rearrange(Y_diag + Y_off, "b c l h p -> b (c l) h p")
    return Y, final_state
```

### 关键精度工程细节
1. **为什么必须写 `segsum`，绝不能写成 `exp(A_cumsum[t]) / exp(A_cumsum[s])`？**  
   因为 `A < 0`，累加几十步后 `A_cumsum` 就会跌破 `-100`，`exp(-100)` 在 BF16/FP32 下直接下溢成 `0.0`，相除立刻爆 `0 / 0 = NaN`。先在 log 域做减法 `A_cumsum[t] - A_cumsum[s] ≤ 0` 再取 `exp`，能保证结果永远安全落在 `(0, 1]`。
2. **`A_cumsum` 与跨块 `states` 强制 FP32**：避免跨块累积误差与慢衰减通道停滞。
3. **推理写回精度警示**：若服务引擎将逐 token 解码状态 `Hₜ` 存成 BF16 并用最近舍入（RNE），小于 `0.5 ULP` 的小写入仍会被吞噬导致推理退化（见 `Cannot Forget, Cannot Stop`）。

---

## 五、原论文核心实验数据（`arXiv:2405.21060`）

### 1. The Pile 300B 预训练与 7 项 Zero-shot 下游评测（Table 1）
相同 GPT-NeoX-20B 分词器与 300B tokens 预算下，Mamba-2 以更少参数（2.7B）同时超越 Mamba-1（2.8B）与 Pythia-2.8B：

| 模型 | Pile ppl ↓ | LAMBADA ppl ↓ | LAMBADA acc ↑ | HellaSwag ↑ | PIQA ↑ | ARC-E ↑ | ARC-C ↑ | WinoGrande ↑ | OpenBookQA ↑ | **7 项平均 ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pythia-2.8B | 6.73 | 5.04 | 64.7 | 59.3 | 74.0 | 64.1 | 32.9 | 59.7 | 35.2 | **55.7** |
| Mamba-2.8B (M1) | 6.22 | 4.23 | 69.2 | 66.1 | 75.2 | 69.7 | 36.3 | 63.5 | 39.6 | **59.9** |
| **Mamba-2-2.7B** | **6.09** | **4.10** | **69.7** | **66.6** | **76.4** | **69.6** | **36.4** | **64.0** | **38.8** | **60.2** |

### 2. MQAR（多查询关联回忆）与状态维 `N` 扩展
- Mamba-1 因受限于 `N = 16` 在 MQAR 上表现吃力；Mamba-2 将 `N` 从 **`16 → 64 → 128 → 256`** 扩展后，MQAR 检索准确率单调大幅跃升，且训练速度远快于 Mamba-1。

### 3. 训练加速与混合架构实证
- **算子提速**：借助 Chunkwise SSD 吃满 Tensor Core，在大状态维（`N = 64–256`）下比 Mamba-1 快 **2×–8×**，并在更短序列长度下反超 FlashAttention-2。
- **Mamba-2-Hybrid（`arXiv:2406.07887`）**：纯 Mamba-2 在极端精准复制与长距离多跳检索上仍弱于全注意力；但只需混入极少量全注意力层（**43% Mamba-2 + 7% Attention + 50% MLP**），即可同时反超纯 Mamba-2 与纯 Transformer。

---

## 六、Mamba-2 仍未解决的 4 个核心问题（指向下一代）

1. **衰减仍是正实数标量 `aₜ ∈ (0, 1)`** → 只能单调遗忘，无法做状态追踪（奇偶校验、群状态翻转）→ 引出 **Mamba-3（复数旋转）** 与 **GDN（`βₜ > 1` 负特征值）**。
2. **离散化仍停在一阶** → 局部建模不够锐利，仍依赖外挂 `Conv1d` → 引出 **Mamba-3（指数梯形 2-tap 离散化）**。
3. **Decode 阶段仍是 SISO（rank-1 外积写入）** → 逐 token 推理从 HBM 读整个 `Hₜ ∈ ℝ^(N×P)` 算术强度仅 `~1 F/B`，100% 卡死在带宽墙 → 引出 **Mamba-3（MIMO rank-r 更新）**。
4. **写入仍是纯加性叠加（`+ Bₜ ⊗ Xₜ`）** → 没有针对单个 key 的定向擦除能力，固定大小状态写多了会产生写入干扰 → 引出 **GDN → KDA → GDN-2（Delta Rule 精准擦写）**。
