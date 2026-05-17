---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, MoE, Sparse, Scaling, DeepSeek, Expert-Specialization]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2401.06066"]
related: ["[[23_MoE_混合专家]]", "[[24_Switch_Transformer]]", "[[DeepSeek-V3]]"]
---

# 25_DeepSeekMoE

> **For future Claude**: This paper (Dai et al., 2024) introduced two key innovations to MoE: fine-grained expert segmentation (splitting experts into smaller units) and shared expert isolation (dedicated shared experts for common knowledge). 25_DeepSeekMoE 16B matches LLaMA2 7B at 40% compute, and the 145B version matches DeepSeek 67B at 28.5% compute. This architecture became the foundation for DeepSeek-V2 and DeepSeek-V3, making it one of the most impactful recent MoE designs.

## 核心思想

25_DeepSeekMoE 针对传统 MoE 架构（如 GShard、Switch Transformer）中**专家冗余度高、专业化程度不足**的问题，提出了两项核心创新：

### 1. 细粒度专家分割（Fine-Grained Expert Segmentation）

传统 MoE 中每个专家是一个完整的 FFN，中间维度与 Dense 模型相同。25_DeepSeekMoE 将每个专家**拆分为 $m$ 个更小的专家**，中间隐层维度缩小为原来的 $1/m$。同时将激活的专家数量从 $K$ 增加到 $mK$，保持总计算量不变。

这一设计的关键优势在于**组合灵活性**大幅提升：从 $\binom{N}{K}$ 种组合方式扩展到 $\binom{mN}{mK}$ 种，使得每个 token 可以获得更精确的专家组合来处理。

### 2. 共享专家隔离（Shared Expert Isolation）

将 $K_s$ 个专家设为**共享专家**，它们对每个 token 都会被激活，不受路由控制。共享专家负责捕获**通用知识**，从而减轻路由专家之间的冗余。路由专家只需专注于各自的专业领域。

## 关键公式

### 1. 细粒度 MoE 层输出

$$
h_t^l = \sum_{i=1}^{mN} g_{i,t} \cdot \text{FFN}_i(u_t^l) + u_t^l
$$

其中门控权重 $g_{i,t}$ 仅在 Top-$(mK)$ 个亲和度分数上非零：

$$
g_{i,t} =
\begin{cases}
s_{i,t}, & \text{if } s_{i,t} \in \text{TopK}(\{s_{j,t} | 1 \leq j \leq mN\}, mK) \\
0, & \text{otherwise}
\end{cases}
$$

### 2. 路由亲和度（Routing Affinity）

$$
s_{i,t} = \text{Softmax}_i\left(u_t^{l\top} e_i^l\right)
$$

其中 $u_t^l$ 是 token 隐状态，$e_i^l$ 是专家 $i$ 的可学习中心向量。

### 3. 完整的 25_DeepSeekMoE 层（含共享专家）

$$
h_t^l = \sum_{i=1}^{K_s} \text{FFN}_i(u_t^l) + \sum_{i=K_s+1}^{mN} g_{i,t} \cdot \text{FFN}_i(u_t^l) + u_t^l
$$

前 $K_s$ 个是共享专家（总是激活），后 $mN - K_s$ 个是路由专家（按 Top-$(mK - K_s)$ 选择）。

### 4. 专家级平衡损失（Expert-Level Balance Loss）

$$
\mathcal{L}_{ExpBal} = \alpha_1 \cdot \sum_{i=1}^{N'} f_i \cdot P_i
$$

- $f_i$：分配给专家 $i$ 的 token 比例
- $P_i$：所有 token 对专家 $i$ 的平均亲和度分数
- $N'$：路由专家总数
- $\alpha_1$：损失权重（16B 模型中为 0.001）

### 5. 设备级平衡损失（Device-Level Balance Loss）

$$
\mathcal{L}_{DevBal} = \alpha_2 \cdot \sum_{i=1}^{D} f_i' \cdot P_i'
$$

将同一设备上的专家分组，计算设备级别的负载均衡，避免某台设备过载。

## 技术细节

### 模型配置

| 配置 | 总参数 | 激活参数 | 共享专家 | 路由专家 | 激活路由专家 | 训练 tokens |
|---|---|---|---|---|---|---|
| 25_DeepSeekMoE 2B | ~2.0B | ~0.3B | 1 | 63 | 7 | - |
| 25_DeepSeekMoE 16B | ~16.4B | ~2.8B | 2 | 64 | 6 | 2T |
| 25_DeepSeekMoE 145B | ~145B | ~22.2B | 4 | 128 | 12 | 进行中 |

每个专家的 FFN 中间维度为标准值的 $1/m$，其中 $m$ 是分割因子。

### 与 GShard/Switch 的关键区别

| 特性 | GShard/Switch | 25_DeepSeekMoE |
|---|---|---|
| 专家粒度 | 粗粒度（完整 FFN） | 细粒度（分割后的 FFN） |
| 路由方式 | Top-1 或 Top-2 | Top-K（K 更大，如 6-12） |
| 共享专家 | 无 | 有（$K_s$ 个共享专家） |
| 专家冗余 | 高（专家间知识重叠多） | 低（专业化程度高） |
| 组合灵活性 | 较低 | 极高（$\binom{mN}{mK}$ 种组合） |

### 训练细节

- **优化器**：AdamW
- **学习率调度**：Warmup + Step Decay
- **平衡损失权重**：$\alpha_1 = 0.001$（16B 模型）
- **数据**：大规模多语言语料库，16B 模型训练 2T tokens

### 消融实验发现

- **细粒度分割的贡献**：移除细粒度分割后性能显著下降
- **共享专家的贡献**：禁用共享专家导致损失从 1.808 恶化到 2.414
- **专家冗余分析**：禁用 DeepSeekMoE 的 Top 专家后性能下降更大，说明其路由专家更专业化、冗余度更低
- **逼近上界**：25_DeepSeekMoE 接近 MoE 模型的理论性能上界（等价于 16 倍 FFN 参数的 Dense 模型）

## 实验结果

### 语言建模

- **25_DeepSeekMoE 2B**：接近同等总参数量的 Dense 模型性能，远超 GShard 2.9B（1.5 倍专家参数）
- **25_DeepSeekMoE 16B**：以约 **40% 的计算量**达到 LLaMA2 7B 的性能水平
- **25_DeepSeekMoE 145B**：以 **28.5% 的计算量**达到 DeepSeek 67B 的性能水平

### 下游任务

- 在语言建模、代码生成、知识密集型任务上表现优异
- 在多项选择题上略弱（因为注意力参数较少，但 FFN 参数更多）
- 整体表现出色，证明了细粒度专家分割的有效性

## 影响与应用

DeepSeekMoE 的设计直接影响了后续的 DeepSeek 模型系列：

- **DeepSeek-V2**（2024）：采用 25_DeepSeekMoE 架构，结合 MLA（Multi-head Latent Attention）
- **DeepSeek-V3**（2024-2025）：671B 参数，37B 激活参数，采用改进的 MoE 设计
- **DeepSeek-R1**（2025）：基于 DeepSeek-V3 的推理模型
- **开源影响**：DeepSeekMoE 的开源推动了 MoE 架构在开源社区的普及
- **行业趋势**：细粒度专家和共享专家的设计理念被其他 MoE 模型借鉴

## 与其他技术的关系

- [[23_MoE_混合专家]] — 25_DeepSeekMoE 是对原始 MoE 的重大改进
- [[24_Switch_Transformer]] — 25_DeepSeekMoE 在 Top-1 路由基础上扩展为 Top-K 细粒度路由
- [[DeepSeek-V3]] — 25_DeepSeekMoE 架构的直接继承者，671B 参数的旗舰模型
- [[DeepSeek-V2]] — 首次采用 25_DeepSeekMoE 架构的生产模型
- [[9_MHA_多头注意力]] — 标准注意力机制，DeepSeek-V2 后被 MLA 替代
- [[13_MLA_多潜注意力]] — DeepSeek-V2 引入的注意力优化，与 MoE 配合使用
- [[激活函数]] — SwiGLU 激活函数在 DeepSeekMoE 的 FFN 中使用
- [[分布式训练]] — Expert Parallelism 对 MoE 训练至关重要
