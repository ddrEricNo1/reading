# 快权重记忆主线精读：DeltaNet → GDN → KDA → GDN-2（含 KDA+ 稳定性警示）

> 参考文献：
> - **DeltaNet**：*Parallelizing Linear Transformers with the Delta Rule over Sequence Length*（Yang et al., NeurIPS 2024, `arXiv:2406.06484`）
> - **GDN**：*Gated Delta Networks: Improving Mamba2 with Delta Rule*（Yang, Kautz, Hatamizadeh, ICLR 2025, `arXiv:2412.06464`）
> - **KDA**：*Kimi Linear: An Expressive, Efficient Attention Architecture*（Moonshot AI, 2025.10, `arXiv:2510.26692`）
> - **GDN-2**：*Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention*（Hatamizadeh, Choi, Kautz, NVIDIA, 2026.05, `arXiv:2605.22791`）
> - **KDA+**：*Understanding and Mitigating Recurrent State Instability*（2026.11, `arXiv:2611.34051`）

---

## 一、核心范式切换：从“加性白板”到“先擦后写的在线记忆表”

RetNet、Mamba-1/2/3 的写入本质上都是**纯加性叠加**（`Sₜ = aₜ·Sₜ₋₁ + kₜvₜᵀ`）：往固定大小的状态矩阵里不断叠加键值对，想把同一个键 `k` 对应的值从 `v_old` 改成 `v_new` 时，旧值擦不掉，读出来永远是新旧混合的噪声（**写入干扰 / Write Interference**）。

**DeltaNet 一脉**把 `Sₜ ∈ ℝ^(d_k × d_v)` 明确当成一张**快权重记忆表（Fast Weight Memory）**，每来一对 `(kₜ, vₜ)` 做一步在线梯度下降（极小化记忆预测误差 `½‖Sᵀkₜ - vₜ‖²`）：**先查出旧记忆里存的值 `Sₜ₋₁ᵀkₜ`，算出残差 `vₜ - Sₜ₋₁ᵀkₜ`，再按步长写回去！**

```text
四代严格嵌套递进公式（统一记号 Sₜ ∈ ℝ^(d_k × d_v)，kₜ 先做 L2 归一化，Dₜ = Diag(αₜ)）：

① DeltaNet (24.06):  Sₜ = (I - βₜ·kₜkₜᵀ)          · Sₜ₋₁ + βₜ·kₜvₜᵀ       [定向精准擦写 + WY 并行]
② GDN      (24.12):  Sₜ = αₜ · (I - βₜ·kₜkₜᵀ)     · Sₜ₋₁ + βₜ·kₜvₜᵀ       [+ 标量全局快速清场 αₜ]
③ KDA      (25.10):  Sₜ = (I - βₜ·kₜkₜᵀ) · Dₜ     · Sₜ₋₁ + βₜ·kₜvₜᵀ       [+ 逐通道独立记忆时钟 Dₜ]
④ GDN-2    (26.05):  Sₜ = (I - kₜ(bₜ⊙kₜ)ᵀ) · Dₜ   · Sₜ₋₁ + kₜ(wₜ⊙vₜ)ᵀ     [+ 逐通道擦除门 bₜ 与写入门 wₜ 解耦]
```

---

## 二、逐代精解：每一代解决什么痛点、留下什么瓶颈？

### 1. DeltaNet（`arXiv:2406.06484`）：把 Delta Rule 搬上 Tensor Core
- **解决什么痛点**：早年的 Delta Rule 转移矩阵 `Pₜ = I - βₜ·kₜkₜᵀ` 是**广义 Householder 矩阵**（非对角），连乘无法像 RetNet/Mamba-2 那样直接展开成简单标量掩码，训练只能逐 token 串行，慢到没法扩展。
- **核心突破（Compact WY / UT 分块表示）**：借用数值线性代数中的 **WY 表示**，把块内 `C = 64` 个连乘 Householder 矩阵打包成 `I - WᵀK`（只需在片上对一个 `64×64` 单位下三角矩阵求逆！），从而把整套递推重新改写成 **3 步大块 Tensor Core GEMM + 1 步跨块状态传递**，首次在工业规模跑通 Delta Rule。
- **额外理论红利**：若允许 `βₜ ∈ (0, 2)`（且 `‖kₜ‖₂ = 1`），对称算子 `I - βₜ·kₜkₜᵀ` 在 `βₜ ∈ (1, 2)` 时产生**负特征值（∈ [-1, 0)）**，天然支持状态翻转与状态追踪，且谱范数恒 `≤ 1` 绝不爆炸！
- **遗留痛点**：**没有全局快速清场机制**。上下文切话题或充斥密集噪声时，DeltaNet 只能靠一个个 key 逐条覆盖，很容易出现记忆拥堵与饱和（在真实上下文 S-NIAH-2/3 检索上反而输给带全局遗忘门的 Mamba-2！）。

### 2. GDN — Gated DeltaNet（`arXiv:2412.06464`）：把 Mamba-2 的全局遗忘嫁接进 DeltaNet
- **核心思路**：一句话——**“全局清场 `αₜ` + 局部手术 `I - βₜkₜkₜᵀ`”**！
  - `αₜ ∈ (0, 1)`（每头标量，沿用 Mamba-2 的 `exp(-Δ·exp(A_log))` 对数衰减）负责在切话题、过噪声段时**一键把整张记忆表打折清空**；
  - `I - βₜkₜkₜᵀ` 负责在保留记忆的同时对单个 key 做**精准覆写**。
- **工程细节（`fla` / Qwen3-Next 标配）**：
  - `Q, K` 经短因果卷积 `Conv1d + SiLU` 后**必须做 L2 归一化**（确保 `‖kₜ‖₂ = 1`，把 `I - βₜkₜkₜᵀ` 的特征值锁死在 `[-1, 1]`）；
  - 输出接 `RMSNormGated`（带 SiLU 门控）与 3:1 混合全注意力/稀疏注意力（如 Qwen3-Next / Qwen3.8-Next）。
- **实测表现（1.3B，FineWeb-Edu 100B tokens，Table 3 六项真实检索平均分）**：

| 模型类别 | 模型（1.3B） | SWDE | SQD | FDA | TQA | NQ | Drop | **6 项平均 ↑** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 纯递推 | RetNet | 14.0 | 28.5 | 7.0 | 54.4 | 16.2 | 17.3 | 22.9 |
| 纯递推 | Mamba-1 | 9.8 | 25.8 | 3.7 | 54.3 | 14.9 | 17.4 | 21.0 |
| 纯递推 | DeltaNet | 17.9 | 30.9 | 18.4 | 53.9 | 17.3 | 18.6 | 26.2 |
| 纯递推 | Mamba-2 | 19.1 | 33.6 | 25.3 | 61.0 | 20.8 | 19.2 | 29.8 |
| **纯递推** | **Gated DeltaNet** | **25.4** | **34.8** | **23.7** | **60.0** | **20.0** | **19.8** | **30.6** |
| 全注意力 | Transformer++ | 29.5 | 38.0 | 52.2 | 58.3 | 22.5 | 21.6 | 37.0 |
| **混合架构** | **Gated DeltaNet-H2** | **38.2** | **40.4** | **50.7** | **63.3** | **24.8** | **23.3** | **40.1** |

- **遗留的两个瓶颈**：① 衰减 `αₜ` 仍是**每头一个标量**，同一头内所有 `d_k` 通道被迫共用同一个记忆半衰期；② 擦除和写入**死绑定在同一个标量 `βₜ`** 上。

### 3. KDA — Kimi Delta Attention（`arXiv:2510.26692`）：给每个通道装上独立记忆时钟
- **解决 GDN 的第 1 个瓶颈**：把标量 `αₜ` 升级成**逐通道对角衰减矩阵 `Dₜ = Diag(αₜ)`**（`αₜ ∈ [0, 1]^(d_k)`）：
  - 先按通道衰减 `S̃ₜ = Dₜ · Sₜ₋₁`（让部分通道管长期文档主题、部分通道管局部语法），再做对称 Delta Rule 更新 `Sₜ = (I - βₜ·kₜkₜᵀ)·S̃ₜ + βₜ·kₜvₜᵀ`。
- **硬核工程贡献（特化 Chunkwise DPLR + WY）**：
  - `Dₜ` 和 `(I - βₜkₜkₜᵀ)` **不再可交换**，转移算子升格为真正的 **DPLR（对角加低秩）**。通用 DPLR 的块并行算法开销极大；Moonshot 利用低秩项同源于 `kₜ` 的特殊结构，推导出**特化 Chunkwise DPLR-WY 算子**，在不明显拖慢吞吐的情况下实现细粒度记忆管理。
- **工业界落地实证（Kimi Linear, 48B-A3B MoE）**：采用 **3:1 混合架构（3 层 KDA + 1 层 MLA 全注意力，NoPE）**，在短文、长文检索（RULER）和 RL 扩展上**全面打平甚至反超全注意力基线**，同时 **KV Cache 省 75%**、1M 上下文解码吞吐高达 **6×**。
- **唯一剩下的瓶颈**：擦除和写入依然共用同一个标量 `βₜ`。

### 4. GDN-2（`arXiv:2605.22791`）与 KDA+ 稳定性警示（`arXiv:2611.34051`）
- **解决 KDA 剩下的第 2 个瓶颈（擦写解耦）**：继承 KDA 的逐通道衰减 `Dₜ = Diag(αₜ)`，把单标量 `βₜ` 拆成两个独立的逐通道向量门：
  - **key 轴擦除门 `bₜ ∈ [0, 1]^(d_k)`**：精细决定从旧记忆中抹除哪些 key 坐标；
  - **value 轴写入门 `wₜ ∈ [0, 1]^(d_v)`**：独立决定新 value 的哪些维度写入记忆（允许“只擦不写”或“轻擦重写”）。
  - 在 1.3B / 100B FineWeb-Edu 评测中，GDN-2 在 RULER 多键检索（Multi-Key NIAH）与语言建模上优于 GDN 和 KDA；其 Chunkwise WY 算子把对角衰减吸收进非对称擦除因子，并强制**对数衰减累积全程 FP32**。
- **⚠️ 极其致命的隐藏工程坑（KDA+ 实测披露！）**：
  - 仔细看 GDN-2 的擦除算子 **`I - kₜ(bₜ ⊙ kₜ)ᵀ`**：因为 `bₜ` 只乘在了右边的 `kₜ` 上，**读出方向是 `bₜ ⊙ kₜ`，修改方向却是 `kₜ`，擦除矩阵不再对称！**
  - **对称 Householder（DeltaNet / GDN / KDA）**在 `βₜ ∈ [0, 2]` 时谱范数恒 `≤ 1`；而**非对称秩一算子的谱范数可以严格 `> 1`**！
  - KDA+（日报第 04 篇）实测：8 条 64K GDN-2 预训练轨迹里有 **3 条爆出 loss NaN**，甚至正常跑完的轨迹中状态元素绝对值也超过 **`10³⁶`**；关闭全部新写入、用 FP64 回放旧状态依然持续指数放大！因此 **KDA+** 指出必须把逐通道擦除改回**对称结构**，才能同时保住细粒度表达力与长序列稳定性。

---

## 三、GDN 极简 Chunkwise WY PyTorch 参考实现（锚点代码）

吃透下面 ~30 行代码（直接对应 `fla` 中的 `naive_chunk_gated_delta_rule`），再看 KDA 和 GDN-2 就只是在 `A_mat` 里把标量 `g` 换成向量 `gk` / 拆开 `b, w`：

```python
import torch

def naive_chunk_gdn(q, k, v, g, beta, chunk_size=64):
    """
    q, k: (B, L, H, K)  已 L2 归一化;  v: (B, L, H, V)
    g:    (B, L, H)     对数标量衰减 log(αₜ) ≤ 0 (FP32)
    beta: (B, L, H)     更新步长 βₜ ∈ (0, 2)
    """
    B_sz, L, H, K = q.shape
    V = v.shape[-1]
    C = chunk_size
    NC = L // C
    q, k, v = [t.float().view(B_sz, NC, C, H, -1).transpose(2, 3) for t in (q, k, v)]  # (B,NC,H,C,D)
    g = g.float().view(B_sz, NC, C, H).transpose(2, 3)                                 # (B,NC,H,C)
    beta = beta.float().view(B_sz, NC, C, H).transpose(2, 3)

    g_cum = torch.cumsum(g, dim=-1)                                                    # 块内对数衰减累积
    diff = g_cum[..., :, None] - g_cum[..., None, :]
    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    tril_inc = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)

    # Step 1: 构造 64×64 单位下三角矩阵并求逆 T = (I + strict_tril(β · K Kᵀ ⊙ exp(Δg)))⁻¹
    k_beta = k * beta.unsqueeze(-1)
    decay_strict = torch.exp(diff.masked_fill(~tril_strict, -torch.inf))
    A_mat = torch.einsum("bnhik,bnhjk->bnhij", k_beta, k) * decay_strict
    eye = torch.eye(C, device=q.device).expand_as(A_mat)
    T = torch.linalg.solve_triangular(eye + A_mat, eye, upper=False, unitriangular=True)

    # Step 2: WY 变换得到 W, U（一次消去块内 64 步耦合）
    u = T @ (v * beta.unsqueeze(-1))
    w = T @ (k_beta * torch.exp(g_cum).unsqueeze(-1))

    # Step 3 & 4: 跨块传 FP32 状态 S + 块内输出 O（全部走 Tensor Core GEMM）
    S = q.new_zeros((B_sz, H, K, V))
    decay_inc = torch.exp(diff.masked_fill(~tril_inc, -torch.inf))
    outs = []
    for c in range(NC):
        v_new = u[:, c] - w[:, c] @ S                                   # 扣除入块历史预测误差
        attn = (q[:, c] @ k[:, c].transpose(-1, -2)) * decay_inc[:, c]
        o_intra = attn @ v_new
        o_inter = (q[:, c] * torch.exp(g_cum[:, c]).unsqueeze(-1)) @ S
        outs.append(o_intra + o_inter)

        # 更新到下一块边界状态
        g_end = g_cum[:, c, :, -1:]
        k_end = k[:, c] * torch.exp(g_end - g_cum[:, c]).unsqueeze(-1)
        S = S * torch.exp(g_end).unsqueeze(-1) + k_end.transpose(-1, -2) @ v_new

    return torch.stack(outs, dim=1).transpose(2, 3).reshape(B_sz, L, H, V)
```

---

## 四、四代横向总结与工程实践 Checklist

| 模型 | 衰减粒度 | 擦除算子对称性 | 擦写解耦 | 核心 Kernel | 最大工程注意点 |
|---|---|---|---|---|---|
| **DeltaNet** | 无全局衰减 | 对称（谱范数 `≤ 1`） | 否（共 `βₜ`） | Chunkwise WY | 无清场门，长文密集背景易饱和 |
| **GDN** | Per-head 标量 `αₜ` | 对称（谱范数 `≤ 1`） | 否（共 `βₜ`） | Chunkwise WY | 工业界最稳基线之一；推理须保护慢衰减头 FP32 |
| **KDA** | **逐通道对角 `Dₜ`** | 对称（谱范数 `≤ 1`） | 否（共 `βₜ`） | 特化 DPLR-WY | 3:1 混 MLA 已在 48B MoE 验证；注意对角反向精度 |
| **GDN-2** | **逐通道对角 `Dₜ`** | **非对称（谱范数可 `> 1`）** | **是（`bₜ, wₜ`）** | 非对称 WY | **强检索但存在旧状态指数放大风险（见 KDA+ 改对称修复）** |

**工程排查三条铁律（与日报第 04 / 06 / 07 篇打通）**：
1. **精度边界**：`g_cum`、下三角求逆 `T`、跨块状态 `S`、以及对角项反向梯度必须留 **FP32**（cuDNN Blackwell 论文实证）；
2. **推理状态保护**：逐 token 解码若用 BF16 存状态 `S`，慢衰减头 `< 0.5 ULP` 更新会被舍入停滞（至少把最慢 10% 头保留 FP32 或用 Stochastic Rounding）；
3. **监控状态范数而非只看 Loss**：一旦使用非对称或复杂转移算子，必须逐层逐头监控 `max(|S|)` 与 Frobenius 范数，防止“Loss 正常但状态已悄悄飙过 `10³⁶`”。
