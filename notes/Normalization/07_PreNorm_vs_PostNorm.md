---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Normalization, Transformer]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2002.04745"]
related: ["[[02_LayerNorm]]", "[[03_RMSNorm]]", "[[16_QKNorm]]"]
---

# PreNorm vs PostNorm（LayerNorm 在 Transformer 中的位置）

> **For future Claude**: Xiong et al. (ICML 2020) theoretically analyze why Pre-LN Transformers are easier to train than Post-LN Transformers. They show via mean-field theory that Post-LN exhibits large gradients near the output layer at initialization, necessitating learning rate warm-up, while Pre-LN has well-behaved gradients and can train without warm-up. This insight made Pre-Norm the dominant configuration in modern LLMs.

## 核心思想

这篇论文回答了一个长期困扰 Transformer 训练的实践问题：**为什么 Post-LN Transformer 需要精心设计的学习率 warm-up，而 Pre-LN Transformer 不需要？**

论文的核心发现是：问题的根源在于 **LayerNorm 的放置位置对梯度动态的根本性影响**。

**两种配置的结构差异：**

**Post-LN（原始 Transformer）：**
```
x → Attention → + x → LayerNorm → FFN → + → LayerNorm → 输出
```
LayerNorm 在残差连接**之后**。

**Pre-LN（GPT-2+ 的主流配置）：**
```
x → LayerNorm → Attention → + x → LayerNorm → FFN → + → 输出
```
LayerNorm 在子层**内部**（残差连接之前）。

## 关键分析

**Post-LN 的梯度问题：**

论文使用平均场理论（mean-field theory）分析了初始化时的梯度行为。关键发现：

对于 Post-LN Transformer，在初始化时：
- **靠近输出层的参数梯度很大**
- 大梯度 + 大学习率 = 训练不稳定
- 这就是为什么必须使用 warm-up：从小学习率开始，逐渐增大，避免初始阶段的大梯度导致发散

对于 Pre-LN Transformer，在初始化时：
- **梯度行为良好（well-behaved）**
- 不会出现梯度爆炸
- 因此不需要 warm-up，可以直接使用较大的学习率

**直觉解释：**

Post-LN 中，LayerNorm 在残差连接之后，这意味着：
- 梯度必须通过 LayerNorm 反向传播
- LayerNorm 的 Jacobian 在某些情况下可能导致梯度放大
- 随着层数增加，这种放大效应累积

Pre-LN 中，LayerNorm 在子层内部：
- 残差连接提供了一条「梯度高速公路」
- 梯度可以不经过 LayerNorm 直接回传
- 这保证了梯度的稳定性

## 关键公式

**Post-LN 的第 $l$ 层：**
$$\mathbf{x}_{l+1} = \text{LN}(\mathbf{x}_l + \mathcal{F}_l(\mathbf{x}_l))$$

**Pre-LN 的第 $l$ 层：**
$$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}_l(\text{LN}(\mathbf{x}_l))$$

其中 $\mathcal{F}_l$ 是第 $l$ 层的子网络（Attention 或 FFN），$\text{LN}$ 是 LayerNorm。

**梯度分析核心结论：**

对于 Post-LN，在初始化时（参数为随机初始化）：
$$\mathbb{E}\left[\left\|\frac{\partial \mathcal{L}}{\partial \theta_l}\right\|\right] \text{ 在 } l \text{ 接近输出层时很大}$$

对于 Pre-LN：
$$\mathbb{E}\left[\left\|\frac{\partial \mathcal{L}}{\partial \theta_l}\right\|\right] \text{ 在所有层都保持 well-behaved}$$

## 技术细节

**实验验证：**

论文在多个任务上验证了理论分析：
- Pre-LN Transformer **无需 warm-up** 即可达到与 Post-LN（带 warm-up）相当的性能
- Pre-LN 的训练时间更短（省去了 warm-up 阶段）
- Pre-LN 需要调节的超参数更少

**Post-LN 的优势（论文也承认）：**

虽然 Pre-LN 训练更稳定，但 Post-LN 在某些情况下可能有轻微的性能优势，因为：
- LayerNorm 在残差连接之后，可以更好地约束残差分支的贡献
- 某些研究表明 Post-LN 在收敛后的最终性能可能略好

**实践中的折中方案：**

后续工作提出了多种折中方案：
- **Sandwich-LN**：在子层前后都加 LayerNorm
- **DeepNorm**：特殊的残差缩放 + Post-LN，使 Post-LN 也能训练深层模型
- **Admin 初始化**：针对 Post-LN 的特殊初始化策略

## 影响与应用

Pre-Norm 配置已成为现代大语言模型的绝对主流：

**采用 Pre-Norm 的模型：**
- **GPT-2 / GPT-3 / GPT-4** (OpenAI)
- **LLaMA / LLaMA 2 / LLaMA 3** (Meta)
- **Mistral / Mixtral** (Mistral AI)
- **Qwen / Qwen 2** (阿里巴巴)
- **PaLM** (Google)
- **DeepSeek** 系列
- 几乎所有 2020 年之后的大语言模型

**仍使用 Post-Norm 的场景：**
- **原始 Transformer** (Vaswani et al., 2017)
- **BERT**：使用 Post-Norm
- **ViT (Vision Transformer)**：部分变体使用 Post-Norm
- 需要极致最终性能且训练资源充足的场景

**典型现代 LLM 架构模式：**
```
residual = x
x = RMSNorm(x)        # Pre-Norm
x = Attention(x)
x = x + residual      # 残差连接

residual = x
x = RMSNorm(x)        # Pre-Norm
x = FFN(x)
x = x + residual      # 残差连接
```

## 与其他技术的关系

- **[[02_LayerNorm]]**：Pre-Norm vs Post-Norm 讨论的是 LayerNorm 的放置位置，LayerNorm 本身是基础。
- **[[03_RMSNorm]]**：现代 LLM 中 Pre-Norm 通常使用 RMSNorm 替代标准 LayerNorm，两者结合是当前最佳实践。
- **[[16_QKNorm]]**：独立于 Pre-Norm/Post-Norm 配置，解决的是注意力机制内部的问题。
- **DeepNorm**：针对 Post-Norm 训练不稳定性提出的改进方案，通过特殊的残差缩放使 Post-Norm 也能训练超深模型。
- **梯度检查点（Gradient Checkpointing）**：与归一化位置无关，但同样影响深层 Transformer 的训练效率。
