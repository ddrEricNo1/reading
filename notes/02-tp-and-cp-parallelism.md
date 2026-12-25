# 分布式并行基础笔记：TP（张量并行）与 CP（上下文并行）

> 在读 Mamba-1 / Mamba-2、原生稀疏注意力（MSA2 / NSA）以及 MoE 技术报告时，**TP** 和 **CP** 是最高频出现的两个并行维度。本笔记用最直观的张量切分视角讲透它们分别切什么、通信什么，以及不同架构（全注意力 / 稀疏注意力 / 线性注意力与 SSM）在它们下面的工程代价。

---

## 一、先在 5D 并行全景图里定位 TP 和 CP

训练一个大模型时，激活张量通常有 `(B, L, D)` 三个核心维度，模型还有层数 `Layers` 和 MoE 专家数 `E`——五种并行恰好分别沿五个维度切分：

| 并行方式 | 切分维度 | 每张卡存什么 | 典型通信原语 | 主要解决什么瓶颈 |
|---|---|---|---|---|
| **DP**（Data Parallel / ZeRO / FSDP） | Batch 维 `B` | 完整（或分片）权重 + 不同样本 | `AllReduce` / `ReduceScatter + AllGather` | 扩大总吞吐、凑大 Global Batch |
| **PP**（Pipeline Parallel） | 层数 `Layers` | 连续若干层 | 点对点 `Send / Recv`（激活/梯度） | 跨多台机器放下超大层数模型 |
| **TP**（Tensor Parallel） | **隐藏维 / 头维 `D, H`** | **单层权重矩阵的 1/TP** | 每层多次 **`AllReduce`** | **单卡放不下权重** & **降低推理延迟** |
| **CP**（Context Parallel） | **序列长度维 `L`** | 完整权重 + **单条长样本的 1/CP 片段** | Ring `Send/Recv` / `All-to-All` / **状态传递** | **单条超长序列的激活/KV 撑爆单卡显存** |
| **EP**（Expert Parallel） | MoE 专家维 `E` | 完整共享层 + 1/EP 个专家 | `All-to-All`（或 FacetMoE 的 `AllGather/RS`） | 放得下数百个 MoE 专家 |

> **易混术语辨析：`Megatron-SP` vs `CP`**  
> 论文里有时会同时出现 **SP（Sequence Parallelism）** 和 **CP（Context Parallelism）**：
> - **Megatron-SP** 通常指依附在 **TP 组内部** 的小技巧——在 TP 切不开的 `LayerNorm / Dropout / 残差` 处临时沿 `L` 切分以省激活显存，把 `AllReduce` 拆成 `ReduceScatter + AllGather`，它并不跨出 TP 组，也不切分 Attention 的序列计算。
> - **CP（Context Parallelism）** 才是真正沿序列长度 `L` 切分**整个前反向计算（含 Attention / SSM）**的独立并行维度，专门用于 64K / 128K / 512K / 1M 超长上下文训练。

---

## 二、TP（Tensor Parallelism，张量并行）

### 1. 核心机制：Megatron-LM 的“列切 + 行切”套路
如果把单个线性层 `Y = X · W` 随便切开，算完一层就得通信一次，代价太高。Megatron-LM 利用神经网络成对出现的两层线性投影（MLP 的 `Up + Down`，或 Attention 的 `QKV + Out`），把通信压到**每两层才做 1 次 `AllReduce`**：

```text
假设 TP = 2（GPU 0 和 GPU 1），完整输入 X: (B, L, D)

1) 第一层按列切（Column Parallel）：W₁ = [ W₁⁽⁰⁾ | W₁⁽¹⁾ ]
   GPU 0 算：Z⁽⁰⁾ = σ( X · W₁⁽⁰⁾ )     ← 逐元素激活 σ 或各头独立 Attention，零通信！
   GPU 1 算：Z⁽¹⁾ = σ( X · W₁⁽¹⁾ )

2) 第二层按行切（Row Parallel）：W₂ = [ W₂⁽⁰⁾ ; W₂⁽¹⁾ ]
   GPU 0 算：Y⁽⁰⁾ = Z⁽⁰⁾ · W₂⁽⁰⁾
   GPU 1 算：Y⁽¹⁾ = Z⁽¹⁾ · W₂⁽¹⁾

3) 汇总（仅 1 次通信）：
   AllReduce(Sum) ──▶ Y = Y⁽⁰⁾ + Y⁽¹⁾ = Z⁽⁰⁾·W₂⁽⁰⁾ + Z⁽¹⁾·W₂⁽¹⁾
```

### 2. 工程特点与硬限制
- **通信高频且卡在关键路径**：标准 Transformer 每层要做 **2 次前向 AllReduce**（Attention 1 次 + MLP 1 次）+ **2 次反向 AllReduce**，通信直接卡在下一层依赖上，极难完全掩盖。
- **硬件铁律：`TP ≤ 8`（锁在单机 NVLink 内）**：机内 NVLink 带宽高达 900 GB/s（H100），而跨机 InfiniBand 只有 50–100 GB/s；TP 一旦跨机，GPU 利用率（MFU）会断崖下跌。

### 3. 直接联系到 Mamba-1 vs Mamba-2
- **Mamba-1 为什么不友好 TP？**  
  Mamba-1 先 `in_proj` 切分出 `x`，过完 `conv1d` 后还要再过一层 `x_proj` 投影出跨全部通道共享的 `B, C` 和低秩 `dt_rank`——为了算完整 `B, C, Δ`，中间还要额外同步，打破了“列切 + 行切 = 1 次 AllReduce”的简洁性。
- **Mamba-2 怎么彻底解决 TP？**  
  1. `in_proj` 改成**一次大并行投影** `[z, x, B, C, dt]`，直接像 Attention 的 `QKV` 一样按头**列切分**；
  2. 每个头独立跑 SSD，零跨卡通信；
  3. `out_proj` 前用 **Group RMSNorm**（按头分组各自算均值方差，**不需要跨卡同步统计量**）；
  4. `out_proj` **行切分**，整层只需 **1 次 AllReduce**！

---

## 三、CP（Context Parallelism，上下文并行）

### 1. 为什么有了 TP 还需要 CP？
假设你在训一个 8B 小模型（权重只占 16 GB，根本不需要 TP），但现在要把上下文拉到 **512K tokens**。单条样本的中间激活 + Attention KV 轻松突破 **100+ GB**，单张 80 GB 卡直接 OOM。

这时必须启用 **CP**：把模型权重完整留在每张卡上，但把**同一条长序列沿长度维 `L` 切成 `CP` 段**（例如 512K 切成 4 张卡，每卡只拿 128K tokens）：

```text
单条超长序列 L = 512K, CP = 4：
  GPU 0 持有: X[0     .. 128K)
  GPU 1 持有: X[128K  .. 256K)
  GPU 2 持有: X[256K  .. 384K)
  GPU 3 持有: X[384K  .. 512K)
```

切完之后，**MLP、LayerNorm、Embedding、线性投影全都是逐 token 独立的（0 通信！）**；唯一需要跨卡通信的，就是**需要看到历史 token 的序列混合层（Attention / 稀疏注意力 / 线性注意力 & SSM）**。

### 2. 三大架构在 CP 下的通信代价对比（最核心的工程差异！）

#### ① 标准全注意力（Softmax Attention）：重通信 + 负载不均
- **Ring Attention**：每张卡握住本地 `Qᵢ`，把本地的 `Kᵢ, Vᵢ` 沿环形链路一跳跳传给其余所有卡，边算局部 Attention 边传下一块 KV。
  - **通信量**：`O(L · d_kv)`，随序列长度 `L` 线性暴涨（512K 下单层就要传数 GB KV）。
  - **因果掩码负载不均坑**：因为有因果掩码，GPU 0（前 128K）几乎不用看后面 384K，算力只有 GPU 3（最后 128K）的几分之一！工程上必须采用 **Zig-Zag / Striped 交错切分**（把最前面和最后面的块配对放同一张卡）才能把负载拉平。
- **DeepSpeed Ulysses**：用 `All-to-All` 把 `(L/CP, H)` 临时转置成 `(L, H/CP)`（每卡算完整长度、但只算几个头），算完再 `All-to-All` 转回来。通信总量小，但并行度受限于 KV 头数 `CP ≤ H_kv`（现代 GQA 模型 KV 头只有 4 或 8 个，CP 很难再往上扩）。

#### ② 原生稀疏注意力（如 MiniMax MSA2 / NSA）：按需剪枝 KV 通信
- 既然每个 Query 最终只看 Top-k 块 KV，就不该傻傻做全量 Ring / AllGather。
- 例如 **MiniMax MSA2**（日报第 01 篇）在 512K、CP=64 下，仅靠因果掩码与拼接样本边界就能比全量 AllGather 少传 **68.7%** KV，结合 Top-k 并集裁剪最高可省 **79.6%**。

#### ③ 线性注意力 / SSM（Mamba-2 / GDN / KDA）：常数级通信的降维打击！
- 线性注意力和 SSM 根本**不需要把历史几万个 token 的 `K, V` 传给下一张卡**！
- 每张卡 `i` 先独立在本地算完自己 128K token 的**局部压缩状态 `H_local[i] ∈ ℝ^(H × N × P)`** 与整段总衰减 `a_seg[i]`，然后卡与卡之间只传递这个**固定大小的边界状态矩阵 `H`**：

```text
线性注意力 / SSM 的 CP 跨卡状态传递：
  1) 各卡并行算本地 chunk 末状态 H_local[i]  (无通信)
  2) 跨卡接力（仅传 H，大小固定 O(H·N·P)）：
       GPU 0 ──[H₀: ~数 MB]──▶ GPU 1 ──[H₁: ~数 MB]──▶ GPU 2 ──[H₂: ~数 MB]──▶ GPU 3
  3) 各卡拿到真实入块状态 H_prev[i] 后，独立修正本卡全部输出 Y_off[i]  (无通信)
```

- **通信量对比**：512K 长文下，全注意力 CP 传的是 **GB 级 KV**，线性注意力 CP 只传 **MB 级压缩状态 `H`**（通信量与长度 `L` 无关，小 2–3 个数量级），而且每张卡计算量**天然 100% 均匀**，完全不需要 Zig-Zag 折腾！

---

## 四、TP vs CP 速查对比与真实大集群配法

| 对比维度 | TP（张量并行） | CP（上下文并行） |
|---|---|---|
| **切分对象** | 权重矩阵 & 头维度（`D, H`） | 序列长度（`L`） |
| **每卡存完整权重吗？** | 否（只存 `1/TP`） | 是（配合 ZeRO/FSDP 时再分片） |
| **核心解决什么** | 模型太大单卡放不下 / 推理压延迟 | 序列太长激活与 KV 撑爆显存 |
| **通信频率与位置** | 极高（每层 2 次前向 + 2 次反向 AllReduce） | 仅发生在 Attention / SSM 序列混合层 |
| **典型硬件域** | **机内 NVLink（通常 `TP = 2, 4, 8`）** | **机内或跨机 IB（如 `CP = 4, 8, 16, 64`）** |
| **对线性/SSM 的特殊影响** | 要求并行投影 + GroupNorm（Mamba-2 专门为此改架构） | **超级利好**：只传常数边界状态 `H`，无负载不均 |

### 工业界典型 5D 组合直觉（例如 64 卡训练 128K 长文模型）
- **最内层（机内最快互联 NVLink）**：放 **`TP = 4` 或 `8`**（扛最高频的 AllReduce）和/或机内 **`CP`**；
- **次内层（高带宽 IB）**：放 **`CP`**（长上下文阶段开大，如 4K 预训练 `CP = 1`，切到 128K/512K 退火阶段开 `CP = 8 ~ 64`）和 **`EP`**（MoE 专家并行）；
- **最外层（通信最轻或最易掩盖）**：放 **`PP`**（点对点传激活）和 **`DP / FSDP`**（梯度异步 overlap）。
