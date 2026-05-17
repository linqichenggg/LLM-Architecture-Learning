---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Attention, Transformer, Linear-Attention, DeltaNet, Kimi]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2510.26692"]
related: ["[[19_Gated_DeltaNet]]", "[[9_MHA_多头注意力]]", "[[20_Lightning_Attention]]"]
---

# KDA — Kimi Delta Attention（键驱动注意力）

> **For future Claude**: KDA (Kimi Delta Attention) is the core linear attention module in Kimi Linear (Moonshot AI, arxiv 2510.26692). It extends Gated DeltaNet with finer-grained gating, achieving the first hybrid linear attention that outperforms full attention across short-context, long-context, and RL scaling. Reduces KV cache by up to 75% and improves decoding throughput by up to 6x for 1M context. Open-sourced with vLLM support.

## 核心思想

KDA（Kimi Delta Attention）是 Moonshot AI 的 Kimi Linear 架构中的核心注意力模块，属于**线性注意力**家族的最新进展。它在 [[19_Gated_DeltaNet]] 的基础上进行了关键改进，首次实现了**混合线性注意力在公平比较下全面超越全注意力**的突破。

传统线性注意力的主要问题是在检索和长上下文任务上表现不佳。KDA 的核心创新是引入了**更细粒度的门控机制**（finer-grained gating），使得有限状态 RNN 的记忆能够被更有效地利用。

KDA 的关键设计理念：
1. **扩展 Delta 规则**：继承 Gated DeltaNet 的 delta 更新规则，实现精确的记忆修改
2. **细粒度门控**：比 Gated DeltaNet 更精细的门控粒度，允许对记忆的不同部分进行独立的擦除和写入控制
3. **硬件高效实现**：通过专门的分块算法（chunkwise algorithm）和对角加低秩（DPLR）转移矩阵的特殊变体实现高硬件效率

## 关键公式

线性注意力的一般形式：
$$O_t = \text{Norm}(Q_t S_t)$$

其中 $S_t$ 是状态矩阵，通过递归更新：
$$S_t = \phi(K_t)^T V_t + S_{t-1}$$

KDA 的状态更新规则（扩展的 delta 规则 + 门控）：
$$S_t = G_t \odot S_{t-1} + \phi(K_t)^T \left(V_t - \phi(K_t) S_{t-1}\right)$$

其中：
- $G_t$ 是**细粒度门控向量**，控制记忆的擦除（比 Gated DeltaNet 的门控更精细）
- $\phi(K_t) S_{t-1}$ 是对当前值的预测
- $V_t - \phi(K_t) S_{t-1}$ 是**预测误差**（delta 项），只更新记忆中出错的部分
- 这种 delta 更新确保记忆修改是**精准的**，而非全局性的

## 技术细节

- **分块算法（Chunkwise Algorithm）**：KDA 采用专门设计的分块处理算法，将序列分成固定大小的块，块内和块间使用不同的计算策略，实现高硬件效率
- **DPLR 转移矩阵**：使用对角加低秩（Diagonal-Plus-Low-Rank）转移矩阵的特殊变体，使得分块内的递归计算可以高效并行化
- **层级混合架构**：KDA 与 [[9_MHA_多头注意力|Multi-Head Latent Attention (MLA)]] 按层交替使用，部分层用 KDA（线性注意力），部分层用 MLA（全注意力），形成混合架构
- **模型规模**：Kimi Linear 使用 3B 激活参数、48B 总参数进行预训练
- **开源实现**：KDA 内核、vLLM 实现、预训练和指令微调模型检查点均已开源

## 影响与应用

- **Kimi Linear**：KDA 是 Kimi Linear 的核心组件，使 Kimi Linear 首次在公平比较下全面超越全注意力
- **效率提升**：
  - KV 缓存使用减少最高 **75%**
  - 1M 上下文解码吞吐量提升最高 **6x**
- **性能表现**：在所有评估任务上（短上下文、长上下文、RL scaling）都以显著优势超越全 MLA
- **开源贡献**：KDA 内核和 vLLM 集成已开源，降低了社区使用门槛
- **里程碑意义**：首次证明线性注意力可以在所有场景下超越全注意力，打破了"线性注意力只能在长上下文下才有优势"的传统认知

## 与其他技术的关系

- [[19_Gated_DeltaNet]]：KDA 直接扩展了 Gated DeltaNet，继承其 delta 规则并引入更细粒度的门控
- [[9_MHA_多头注意力]]：KDA 与 MLA（Multi-Head Latent Attention）按层混合使用，互补长短距离建模能力
- [[20_Lightning_Attention]]：同属线性注意力家族，Lightning Attention 通过 tiling 策略解决因果线性注意力的 cumsum 问题，KDA 通过 delta 规则 + 门控解决记忆精度问题
- [[26_DSA_动态稀疏注意力]]：同为高效注意力方案，DSA 走稀疏化路线，KDA 走线性化路线
- [[27_CSA_HCA]]：同为混合注意力架构，CSA/HCA 是稀疏注意力的混合，KDA 是线性注意力与全注意力的混合
