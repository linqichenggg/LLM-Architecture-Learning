---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, MoE, Sparse, Scaling, Conditional-Computation]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/1701.06538"]
related: ["[[24_Switch_Transformer]]", "[[25_DeepSeekMoE]]", "[[Transformer]]"]
---

# MoE 混合专家（Sparsely-Gated Mixture-of-Experts）

> **For future Claude**: This is the foundational paper (Shazeer et al., 2017) that introduced the Sparsely-Gated MoE layer to deep learning, enabling over 1000x model capacity increases with minimal computational overhead. It established the core gating + sparse activation paradigm that all subsequent MoE models build upon. Essential reading for understanding the MoE lineage from Google Brain.

## 核心思想

本文的核心创新是将**稀疏门控混合专家层（Sparsely-Gated MoE Layer）**引入深度学习模型中。传统的神经网络中，每个输入都会经过所有参数计算，这限制了模型容量只能随计算量线性增长。MoE 层通过**条件计算（Conditional Computation）**打破了这一限制——对于每个输入，只激活少量专家子网络，从而实现模型容量的超线性扩展。

具体来说，MoE 层包含大量（可达数千个）前馈子网络（即"专家"），以及一个可训练的**门控网络（Gating Network）**。门控网络根据输入动态选择少量专家进行计算，未被选中的专家不消耗计算资源。这使得模型可以拥有"超大规模"的参数量（论文中扩展到 1370 亿参数），同时每个输入的实际计算量仅与被激活的少数专家成正比。

## 关键公式

### 1. 稀疏门控函数（Noisy Top-K Gating）

门控网络首先计算每个专家的原始分数，加入可调噪声后取 Top-K：

$$
G(x) = \text{Softmax}(\text{TopK}(H(x), k))
$$

其中 $H(x)$ 的计算方式为：

$$
H(x) = x \cdot W_g + \text{StandardNormal}() \cdot \text{Softplus}(x \cdot W_{noise})
$$

- $W_g$ 是门控权重矩阵
- $W_{noise}$ 是噪声权重矩阵
- $\text{TopK}$ 函数将除前 $k$ 大值以外的所有值设为 $-\infty$
- Softmax 仅在 Top-K 专家上归一化

### 2. MoE 层输出

$$
y = \sum_{i=1}^{n} G(x)_i \cdot E_i(x)
$$

其中 $E_i(x)$ 是第 $i$ 个专家的输出，$G(x)_i$ 是门控网络分配给该专家的权重。

### 3. 负载均衡损失（Importance Loss）

为防止门控网络坍缩到只使用少数专家，引入辅助损失：

$$
L_{importance} = \text{CV}\left(\sum_{x \in B} G(x)\right)^2
$$

其中 CV 是变异系数（Coefficient of Variation），$B$ 是一个 batch。该损失鼓励各专家被均匀选择。

### 4. 负载损失（Load Loss）

进一步确保各专家处理的 token 数量均衡：

$$
L_{load} = \text{CV}(\text{Load}(X))^2
$$

其中 $\text{Load}(X)$ 统计每个专家实际处理的 token 数量。

## 技术细节

### 门控机制设计

- **噪声的作用**：训练时加入的可调噪声有助于探索不同的专家分配方案，提高模型的鲁棒性。噪声量通过 $W_{noise}$ 学习。
- **Top-K 稀疏性**：只激活 K 个专家（论文中 K 通常为 2-4），其余专家输出为零，这是计算效率的关键。
- **可训练的稀疏度**：噪声的大小是可学习的，允许模型自适应地调整稀疏程度。

### 模型架构

- MoE 层被**卷积式地**插入堆叠的 LSTM 层之间
- 每个专家是一个简单的前馈网络（两层全连接 + ReLU）
- 专家数量从 2 到 131072 不等
- 模型最大规模达到 1370 亿参数

### 分布式训练

- 专家分布在不同的计算设备上（Expert Parallelism）
- 引入了专家容量因子（Capacity Factor）来控制每个专家最多处理的 token 数
- 当某专家超容量时，多余的 token 会被丢弃（通过残差连接传递）

### 训练细节

- 在 Google 的 1 Billion Word Benchmark 上训练语言模型
- 也在机器翻译任务（WMT En-Fr, En-De）上验证
- 使用 SGD 优化器
- 辅助损失权重 $\alpha$ 通常设为 0.01

## 实验结果

- **语言建模**：在 1 Billion Word Benchmark 上，MoE 模型以更低的计算成本取得了优于当时 SOTA 的结果
- **机器翻译**：在 WMT 翻译任务上也展示了显著的性能提升
- **容量扩展**：实现了超过 1000 倍的模型容量提升，同时计算效率损失极小
- 论文中最大的模型包含 1370 亿参数，分布在 256 个 GPU 上

## 影响与应用

这篇论文奠定了现代 MoE 架构的基础，后续几乎所有 MoE 相关工作都建立在此之上：

- **GShard**（Google, 2020）：将 MoE 扩展到 6000 亿参数，用于多语言翻译
- **Switch Transformer**（Google, 2021）：简化路由为 Top-1，扩展到万亿参数
- **Mixtral 8x7B**（Mistral, 2024）：开源 MoE 模型，在推理中广泛使用
- **GPT-4**（OpenAI, 2023）：据传采用 MoE 架构
- **25_DeepSeekMoE**（DeepSeek, 2024）：在 MoE 基础上进一步创新

## 与其他技术的关系

- [[24_Switch_Transformer]] — 本文的直接继承者，简化了路由机制
- [[25_DeepSeekMoE]] — 在本文基础上引入细粒度专家分割和共享专家
- [[Transformer]] — MoE 最常见的载体架构
- [[9_MHA_多头注意力]] — MoE 通常与注意力机制配合使用
- [[激活函数]] — 专家网络内部使用 ReLU/4_GELU 等激活函数
- [[分布式训练]] — MoE 需要特殊的 Expert Parallelism 策略
