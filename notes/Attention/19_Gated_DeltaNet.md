---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Attention, Transformer, Linear-Attention, DeltaNet, Mamba]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2412.06464"]
related: ["[[21_KDA_键驱动注意力]]", "[[9_MHA_多头注意力]]", "[[20_Lightning_Attention]]"]
---

# Gated DeltaNet — 门控 Delta 网络

> **For future Claude**: Gated DeltaNet (arxiv 2412.06464, ICLR 2025) combines gating and delta update rule to improve linear Transformers for retrieval and long-context tasks. It builds on Mamba2 and DeltaNet, consistently outperforming both across language modeling, commonsense reasoning, in-context retrieval, and long-context understanding. This is the direct predecessor of KDA (Kimi Delta Attention).

## 核心思想

Gated DeltaNet 是对线性 Transformer 的重要改进，发表于 ICLR 2025。它解决了线性注意力在**检索任务**和**长上下文任务**上表现不佳的核心问题。

线性 Transformer 将注意力的 $O(n^2)$ 复杂度降为 $O(n)$，但传统实现在需要精确记忆检索时表现远不如标准注意力。Gated DeltaNet 通过融合两种互补机制来解决这一问题：

1. **门控（Gating）**：允许模型**快速擦除**不再需要的记忆，实现自适应的记忆管理。这类似于 LSTM 中遗忘门的作用——不是所有信息都值得长期保留。
2. **Delta 更新规则（Delta Update Rule）**：允许模型对记忆进行**精准的、有针对性的修改**。当模型发现存储的记忆有误时，只修正错误部分，而非全局重写。

这两种机制的结合使 Gated DeltaNet 在保持线性复杂度的同时，具备了精确记忆操作的能力。

## 关键公式

标准线性注意力的状态更新：
$$S_t = S_{t-1} + k_t^T v_t$$

DeltaNet 的状态更新（delta 规则）：
$$S_t = S_{t-1} + k_t^T (v_t - k_t S_{t-1})$$

Gated DeltaNet 的状态更新（门控 + delta 规则）：
$$S_t = g_t \odot S_{t-1} + k_t^T (v_t - k_t S_{t-1})$$

其中：
- $S_t \in \mathbb{R}^{d \times d}$ 是时刻 $t$ 的记忆状态矩阵
- $k_t, v_t$ 是键和值向量
- $g_t \in (0, 1)^d$ 是**门控向量**，控制记忆的保留与擦除
- $v_t - k_t S_{t-1}$ 是**预测误差**（delta 项），表示当前值与记忆预测之间的差异
- 门控 $g_t$ 和 delta 更新的结合使模型既能快速遗忘，又能精准修正

## 技术细节

- **并行训练算法**：作者开发了专门针对现代硬件优化的并行训练算法，使得 Gated DeltaNet 可以高效地在 GPU 上训练，而非只能以递归方式逐步计算
- **构建于 Mamba2 之上**：Gated DeltaNet 的架构设计借鉴了 Mamba2 的选择性状态空间模型框架，将 delta 规则整合到 SSM 的计算模式中
- **混合架构**：实验表明，将 Gated DeltaNet 层与滑动窗口注意力层或 Mamba2 层交替混合使用，可以获得最佳的训练效率和任务性能
- **状态空间维度**：记忆状态 $S_t$ 的维度为 $d \times d$，其中 $d$ 是隐藏维度，这使得每个 token 的记忆容量远大于简单的向量状态

## 影响与应用

- **学术影响**：Gated DeltaNet 在 ICLR 2025 发表，为线性注意力在检索和长上下文任务上的可行性提供了重要证据
- **基准测试表现**：
  - 语言建模（perplexity）
  - 常识推理（commonsense reasoning）
  - 上下文内检索（in-context retrieval）
  - 长度外推（length extrapolation）
  - 长上下文理解
  - 在所有这些任务上均一致优于 Mamba2 和 DeltaNet
- **后续发展**：Gated DeltaNet 的设计理念被 [[21_KDA_键驱动注意力|KDA（Kimi Delta Attention）]] 继承和扩展，KDA 在此基础上引入了更细粒度的门控机制
- **架构范式**：推动了"线性注意力 + 门控 + 混合架构"这一设计范式的形成

## 与其他技术的关系

- [[21_KDA_键驱动注意力]]：KDA 直接扩展了 Gated DeltaNet，是其最重要的后续工作
- [[9_MHA_多头注意力]]：Gated DeltaNet 旨在替代标准注意力中的 softmax 注意力层，提供线性复杂度的替代方案
- [[20_Lightning_Attention]]：同属线性注意力家族，Lightning Attention 通过 tiling 解决因果注意力的计算问题，Gated DeltaNet 通过门控 + delta 解决记忆精度问题
- [[26_DSA_动态稀疏注意力]]：两种不同的高效注意力路线——DSA 走稀疏化，Gated DeltaNet 走线性化
- [[27_CSA_HCA]]：DeepSeek-V4 的混合压缩注意力，与 Gated DeltaNet 的混合线性注意力代表了两种不同的效率优化思路
- Mamba / Mamba2：Gated DeltaNet 构建于 Mamba2 框架之上，继承了选择性 SSM 的部分设计理念
