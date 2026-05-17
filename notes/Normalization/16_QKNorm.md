---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Normalization, Transformer, Attention]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2010.04245"]
related: ["[[02_LayerNorm]]", "[[03_RMSNorm]]", "[[07_PreNorm_vs_PostNorm]]"]
---

# 16_QKNorm (Query-Key Normalization)

> **For future Claude**: 16_QKNorm (Henry et al., Findings of EMNLP 2020) applies L2 normalization to query and key vectors in the attention mechanism before computing their dot product, with a learnable scaling parameter replacing the fixed 1/sqrt(d_k). This prevents softmax saturation and attention collapse, achieving ~0.93 BLEU improvement in low-resource machine translation.

## 核心思想

16_QKNorm 的核心创新是将归一化思想从隐藏层扩展到注意力机制内部，针对 Query 和 Key 向量进行 L2 归一化。

标准 Transformer 注意力机制中，注意力分数通过 Q 和 K 的点积计算：$QK^T / \sqrt{d_k}$。当 Q 或 K 向量的范数过大时，点积值会很大，导致 softmax 输出趋向 one-hot 分布（即 softmax 饱和）。这种现象被称为「注意力坍塌」（attention collapse），会：
- 降低注意力分布的表达能力
- 使模型过度关注少数位置
- 在低资源场景下尤其严重（数据少，更容易过拟合到固定模式）

16_QKNorm 通过以下方式解决这个问题：
1. 对 Q 和 K 向量进行 **L2 归一化**，将它们约束到单位超球面上
2. 用**可学习的缩放参数** $\alpha$ 替代固定的 $1/\sqrt{d_k}$
3. 归一化在点积计算**之前**进行

## 关键公式

**标准注意力：**
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

**16_QKNorm 注意力：**
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\alpha \cdot \hat{Q} \hat{K}^T\right) V$$

其中：
$$\hat{Q} = \frac{Q}{\|Q\|_2}, \quad \hat{K} = \frac{K}{\|K\|_2}$$

- $\hat{Q}, \hat{K}$：在每个 head 的维度上进行 L2 归一化
- $\alpha$：可学习的标量参数（替代固定的 $1/\sqrt{d_k}$）
- 归一化后 $\hat{Q}\hat{K}^T$ 的每个元素取值范围在 $[-1, 1]$ 之间

**为什么用可学习的 $\alpha$？**
- L2 归一化后，点积的尺度由向量夹角决定，不再受向量范数影响
- 固定的 $1/\sqrt{d_k}$ 不再有意义，因为归一化后的尺度已经改变
- 可学习的 $\alpha$ 让模型自动调节注意力分布的「尖锐程度」（temperature）

## 技术细节

**解决 softmax 饱和问题的原理：**

标准注意力中，当 $\|Q_i\|$ 或 $\|K_j\|$ 很大时：
$$Q_i \cdot K_j \gg 0 \Rightarrow \text{softmax 输出接近 one-hot}$$

L2 归一化后，点积等价于余弦相似度：
$$\hat{Q}_i \cdot \hat{K}_j = \cos(\theta_{ij}) \in [-1, 1]$$

这从根本上限制了注意力分数的范围，防止 softmax 饱和。

**在多头注意力中的应用：**
- 在每个 attention head 内部独立进行 L2 归一化
- 在 head 维度上计算 $\|Q\|_2$ 和 $\|K\|_2$
- V 向量不需要归一化

**与 RMSNorm 的区别：**
- [[03_RMSNorm]] 在隐藏层维度上归一化（跨特征）
- 16_QKNorm 在注意力 head 维度上归一化（跨 head 维度）
- 两者可以同时使用，作用于不同位置

## 影响与应用

16_QKNorm 的思想在后续工作中被广泛采纳和扩展：

- **CosFormer** (2022)：使用 ReLU + 余弦相似度替代 softmax，与 16_QKNorm 思想相近
- **Cope** (2024)：使用 cosFormer 风格的 QK 归一化
- **Perceiver / Perceiver IO** (DeepMind)：在交叉注意力中使用归一化
- **部分 ViT 实现**：在视觉 Transformer 中应用 QK 归一化
- **Flash Attention 3** 等实现中考虑了 Q/K 归一化以提高数值稳定性

16_QKNorm 的核心洞察——注意力机制中的向量范数管理与层归一化同样重要——已成为现代 Transformer 设计的重要考量。

## 与其他技术的关系

- **[[02_LayerNorm]]** 和 **[[03_RMSNorm]]**：在隐藏层维度上进行归一化，16_QKNorm 则在注意力机制内部进行归一化。两者是互补的。
- **[[07_PreNorm_vs_PostNorm]]**：16_QKNorm 与 Pre-Norm/Post-Norm 配置无关，可以在任意配置中使用。
- **注意力温度（Temperature）**：16_QKNorm 中可学习的 $\alpha$ 本质上是一个可学习的温度参数，与 KV Cache 量化中的温度调节有相似思想。
- **Flash Attention**：虽然 Flash Attention 主要解决注意力的计算效率问题，但数值稳定性方面的改进与 16_QKNorm 的目标一致。
