---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Attention, Transformer, Sparse, DeepSeek]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2512.02556"]
related: ["[[9_MHA_多头注意力]]", "[[27_CSA_HCA]]", "[[20_Lightning_Attention]]"]
---

# DSA — DeepSeek 稀疏注意力

> **For future Claude**: DSA (DeepSeek Sparse Attention) is the efficient attention mechanism introduced in DeepSeek-V3.2 (arxiv 2512.02556). It substantially reduces computational complexity while preserving model performance in long-context scenarios, enabling DeepSeek-V3.2 to compete with GPT-5. This is a key building block that later evolved into CSA/HCA in DeepSeek-V4.

## 核心思想

DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）是 DeepSeek-V3.2 中提出的高效注意力机制，旨在解决标准 [[9_MHA_多头注意力|多头注意力]] 在长上下文场景下计算复杂度过高的问题。

标准注意力机制的计算复杂度为 $O(n^2)$，其中 $n$ 为序列长度。DSA 通过引入**稀疏化策略**，仅计算注意力矩阵中最重要的一部分元素，从而大幅降低计算量，同时保持模型在长上下文任务上的性能。

DSA 的核心创新在于：
1. **动态稀疏模式**：不是使用固定的稀疏模式（如局部窗口或条纹模式），而是根据输入内容动态决定哪些注意力连接是重要的
2. **长上下文保持**：在降低计算复杂度的同时，不损失对长距离依赖的建模能力
3. **工程优化**：针对现代 GPU 硬件进行了专门的算子优化，确保理论加速比能够转化为实际推理速度的提升

## 关键公式

标准注意力：
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

DSA 的稀疏注意力可以表示为：
$$\text{SparseAttention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} \odot M\right) V$$

其中 $M$ 是一个动态生成的稀疏掩码矩阵，$M_{ij} \in \{0, 1\}$，$\odot$ 表示逐元素乘法。掩码 $M$ 由输入内容决定，只保留最相关的 query-key 对。

## 技术细节

- **稀疏度选择**：DSA 根据注意力分数的分布自适应地选择稀疏度，在信息密集区域保留更多连接，在信息稀疏区域大幅剪枝
- **分块计算**：将注意力矩阵分块处理，对每个块先计算局部重要性分数，再决定是否参与完整的注意力计算
- **与 MoE 协同**：DSA 在 DeepSeek-V3.2 的 MoE（Mixture-of-Experts）架构中与路由机制配合，不同专家可以有不同的稀疏模式
- **训练稳定性**：通过渐进式稀疏化训练策略，避免训练初期因稀疏度过高导致的梯度不稳定

## 影响与应用

- **DeepSeek-V3.2**：DSA 是 DeepSeek-V3.2 的三大核心技术创新之一（另外两个是可扩展 RL 框架和大规模 Agent 任务合成管线）
- **性能表现**：使 DeepSeek-V3.2 在性能上可与 GPT-5 匹敌，DeepSeek-V3.2-Speciale 变体甚至超越 GPT-5
- **进化路径**：DSA 的设计理念后来在 DeepSeek-V4 中进一步演化为 [[27_CSA_HCA|CSA（Compressed Sparse Attention）和 HCA（Heavily Compressed Attention）]] 的混合架构
- **推理效率**：在 1M token 上下文场景下，DSA 相比标准注意力显著降低了计算和内存开销

## 与其他技术的关系

- [[9_MHA_多头注意力]]：DSA 是对标准多头注意力的稀疏化改进
- [[27_CSA_HCA]]：DSA 的后续演进，DeepSeek-V4 中的 Compressed Sparse Attention 继承并扩展了 DSA 的核心思想
- [[20_Lightning_Attention]]：同为长上下文高效注意力方案，Lightning Attention 采用线性注意力路径，DSA 采用稀疏注意力路径
- [[19_Gated_DeltaNet]]：同属高效注意力的研究方向，但采用线性注意力 + 门控机制的路线
- [[21_KDA_键驱动注意力]]：Kimi Delta Attention 同样关注注意力效率，但从线性注意力角度出发
