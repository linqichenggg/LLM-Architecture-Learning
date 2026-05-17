---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Attention, Transformer, MHA]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/1706.03762v7"]
related: ["[[11_MQA_多查询注意力]]", "[[12_GQA_分组查询注意力]]", "[[13_MLA_多潜注意力]]", "[[14_Sparse_Attention]]", "[[15_SWA_滑动窗口注意力]]"]
---

# MHA 多头注意力 (Multi-Head Attention)

> **For future Claude**: Multi-Head Attention (MHA) is the foundational attention mechanism introduced in "Attention Is All You Need" (Vaswani et al., 2017). It projects queries, keys, and values into multiple parallel subspaces (heads) and computes attention independently in each, then concatenates the results. This is the baseline that all later attention variants (MQA, GQA, MLA) modify to reduce KV cache or improve efficiency.

## 核心思想

MHA 的核心创新在于**并行多子空间注意力**。传统的单头注意力将所有信息压缩到一个注意力分布中，存在"平均化"问题——不同类型的语义关系（语法、语义、长距离依赖等）被混在一起。MHA 通过以下方式解决：

1. **多头并行计算**：将 Q、K、V 分别通过不同的线性投影映射到 h 个不同的子空间，在每个子空间独立计算注意力
2. **独立子空间学习**：每个注意力头可以学习关注不同类型的模式（如语法关系、语义相似性、长距离依赖等）
3. **拼接融合**：将所有头的输出拼接后再做线性变换，融合来自不同子空间的信息

这种设计让模型能够**同时关注来自不同位置、不同表示子空间的信息**，显著增强了模型的表达能力。

## 关键公式

**缩放点积注意力（Scaled Dot-Product Attention）：**

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

其中 $\sqrt{d_k}$ 是缩放因子。当 $d_k$ 较大时，点积的量级会增大，导致 softmax 进入梯度极小的饱和区域。缩放因子用于缓解这一问题。

**多头注意力（Multi-Head Attention）：**

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O$$

其中每个头的计算为：

$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

**投影矩阵维度：**
- $W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$
- $W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$
- $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$
- $W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}$

## 技术细节

**原始 Transformer 的参数设置：**
- $h = 8$ 个注意力头
- $d_{\text{model}} = 512$
- $d_k = d_v = d_{\text{model}} / h = 64$
- 多头注意力的总计算量与单头全维度注意力相近，因为每个头的维度缩小了 h 倍

**三种注意力应用：**

1. **编码器自注意力（Encoder Self-Attention）**：Q、K、V 均来自编码器前一层的输出，每个位置可以关注所有位置
2. **解码器掩码自注意力（Masked Self-Attention）**：通过将非法连接的 softmax 输入设为 $-\infty$，确保每个位置只能关注其之前的位置（自回归特性）
3. **编码器-解码器注意力（Encoder-Decoder Attention）**：Q 来自解码器前一层，K、V 来自编码器输出，让解码器关注输入序列的所有位置

**注意力头的行为差异：**

论文的可视化分析表明，不同的注意力头明显学习了不同的任务——许多头展现出与句子语法和语义结构相关的行为，包括长距离依赖追踪和指代消解。

## 影响与应用

MHA 是几乎所有现代大语言模型的标准组件：
- **GPT 系列**（GPT-1/2/3/4）：解码器中的掩码自注意力
- **BERT**：编码器中的双向自注意力
- **T5**：编码器-解码器全注意力
- **LLaMA/Mistral/Qwen** 等开源模型的基础架构

几乎所有后续注意力变体（[[11_MQA_多查询注意力]]、[[12_GQA_分组查询注意力]]、[[13_MLA_多潜注意力]]）都是对 MHA 的 KV cache 优化。

## 与其他技术的关系

- [[11_MQA_多查询注意力]]：MHA 的极端简化——所有头共享同一组 K、V
- [[12_GQA_分组查询注意力]]：MHA 和 MQA 的折中方案——分组共享 K、V
- [[13_MLA_多潜注意力]]：通过低秩压缩替代显式 K、V 缓存，超越 MHA 的表达能力
- [[14_Sparse_Attention]]：对 MHA 的注意力矩阵进行稀疏化，降低计算复杂度
- [[15_SWA_滑动窗口注意力]]：用局部窗口限制 MHA 的注意力范围，实现线性复杂度
