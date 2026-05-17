---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Normalization, Transformer]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/1607.06450"]
related: ["[[03_RMSNorm]]", "[[07_PreNorm_vs_PostNorm]]", "[[16_QKNorm]]"]
---

# LayerNorm (Layer Normalization)

> **For future Claude**: Layer Normalization (Ba et al., 2016) normalizes neuron activations across all features within a single layer for each sample, eliminating dependency on mini-batch size. It became the standard normalization technique in Transformers and RNNs due to its training/test consistency and straightforward application to sequential models.

## 核心思想

Layer Normalization 的核心创新在于将归一化的统计量计算维度从「跨 batch」转变为「跨层内所有神经元」。

Batch Normalization (BN) 在 mini-batch 维度上计算均值和方差，这带来两个问题：
1. **依赖 batch size**：小 batch 时统计量不稳定，大 batch 时内存开销大
2. **难以应用于 RNN**：序列长度可变，不同时间步的统计量不一致

LayerNorm 解决了这两个问题。对于单个样本，它在单层内所有神经元的激活值上计算均值和方差，然后进行归一化。这意味着：
- 每个样本独立计算，不依赖 batch 中其他样本
- 训练和推理时执行完全相同的计算（BN 在推理时使用运行均值/方差）
- 可以直接应用于 RNN，在每个时间步独立计算归一化统计量

## 关键公式

给定层的输入向量 $\mathbf{h} \in \mathbb{R}^d$，LayerNorm 的计算如下：

$$\mu = \frac{1}{d} \sum_{i=1}^{d} h_i$$

$$\sigma^2 = \frac{1}{d} \sum_{i=1}^{d} (h_i - \mu)^2$$

$$\hat{h}_i = \frac{h_i - \mu}{\sqrt{\sigma^2 + \epsilon}}$$

$$\text{LayerNorm}(\mathbf{h}) = \gamma \odot \hat{h} + \beta$$

其中：
- $\mu, \sigma^2$ 是在同一层所有神经元上计算的均值和方差
- $\epsilon$ 是防止除零的小常数
- $\gamma, \beta$ 是可学习的缩放和偏移参数（per-neuron），在归一化之后、激活函数之前应用

## 技术细节

**与 Batch Normalization 的关键区别：**

| 维度 | BatchNorm | LayerNorm |
|------|-----------|-----------|
| 统计量计算 | 跨 batch（同特征） | 跨特征（同样本） |
| batch 依赖 | 是 | 否 |
| 训练/推理一致性 | 不一致（运行统计量） | 一致 |
| RNN 适用性 | 困难 | 直接适用 |
| 推理时行为 | 需要额外的运行均值/方差 | 与训练完全相同 |

**在 RNN 中的应用：** 在每个时间步 $t$，对隐藏状态 $\mathbf{h}^{(t)}$ 独立计算 LayerNorm，不受其他时间步影响。这对稳定 RNN 的隐藏状态动态特别有效。

**计算开销：** LayerNorm 的主要计算开销来自均值和方差的计算，以及后续的归一化操作。虽然单次操作比 BN 略慢（因为 BN 可以利用 batch 维度并行），但消除了维护运行统计量的复杂性。

## 影响与应用

LayerNorm 是 Transformer 架构的标准组件，被几乎所有主流大语言模型采用：

- **原始 Transformer** (Vaswani et al., 2017)：引入了 LayerNorm
- **GPT 系列** (GPT-1/2/3/4)：使用 Pre-LayerNorm 配置
- **BERT**：Transformer encoder 中的标准 LayerNorm
- **LLaMA, Mistral, Qwen** 等现代 LLM：通常使用 RMSNorm（LayerNorm 的简化变体）
- **T5**：使用 RMSNorm 替代标准 LayerNorm

LayerNorm 的成功催生了多种变体，包括 [[03_RMSNorm]]（去掉均值中心化，只保留缩放）和 DeepNorm 等。

## 与其他技术的关系

- **[[03_RMSNorm]]**：LayerNorm 的简化版本，移除了均值中心化步骤，计算更高效且效果相当。现代 LLM（如 LLaMA）普遍采用 RMSNorm。
- **[[07_PreNorm_vs_PostNorm]]**：LayerNorm 在 Transformer 中的放置位置（残差块之前 vs 之后）对训练稳定性和最终性能有重大影响。Pre-Norm 配置现已成为主流。
- **[[16_QKNorm]]**：将归一化思想应用于注意力机制中的 Query 和 Key 向量，解决 softmax 饱和问题。
- **Batch Normalization**：LayerNorm 的前身，解决了 BN 对 batch size 的依赖和 RNN 不适用的问题。
