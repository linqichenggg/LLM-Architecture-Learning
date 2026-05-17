---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Attention, Transformer, Linear-Attention, CUDA, Triton]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2401.04658"]
related: ["[[19_Gated_DeltaNet]]", "[[21_KDA_键驱动注意力]]", "[[9_MHA_多头注意力]]"]
---

# Lightning Attention — 闪电注意力

> **For future Claude**: Lightning Attention-2 (arxiv 2401.04658) is the first practical implementation that allows linear attention to achieve its theoretical computational advantages. It uses a tiling strategy separating intra-block (conventional attention) and inter-block (linear attention kernel tricks) computation, implemented in Triton for IO-awareness. Maintains constant training speed regardless of sequence length. Source: https://github.com/OpenNLPLab/lightning-attention

## 核心思想

Lightning Attention-2 解决了线性注意力在实际部署中的一个关键障碍：**因果设置下的累积求和（cumsum）问题**。

线性注意力理论上具有 $O(n)$ 的计算复杂度，可以处理无限长序列而不降低速度。但在因果注意力（即每个 token 只能看到之前的 token）的设置下，现有的实现方法需要进行累积求和操作，这在 GPU 上会导致严重的**内存访问瓶颈**，使得实际速度远低于理论值。

Lightning Attention-2 的核心创新是采用**分块策略（Tiling Strategy）**，将注意力计算分为两个层次：

1. **块内（Intra-block）**：在每个块内部，使用**传统的注意力计算**方式。因为块的大小是固定的（通常较小），传统注意力的 $O(b^2)$ 复杂度（$b$ 为块大小）是可控的。
2. **块间（Inter-block）**：在块之间，使用**线性注意力的核技巧**。通过维护一个全局状态向量，块间的信息传递是线性复杂度的。

这种分块策略巧妙地绕开了因果线性注意力的 cumsum 问题——块内不需要 cumsum（直接用传统注意力），块间的状态传递是自然的递归过程。

## 关键公式

标准线性注意力：
$$O_i = \frac{\sum_{j=1}^{i} \phi(Q_i)^T \phi(K_j) V_j}{\sum_{j=1}^{i} \phi(Q_i)^T \phi(K_j)}$$

Lightning Attention-2 的分块计算：

**块内计算**（第 $b$ 个块内，位置 $i$ 到 $i+b-1$）：
$$O_{\text{intra}} = \text{StandardAttention}(Q_{b}, K_{b}, V_{b})$$

**块间计算**（利用累积状态 $S_{b-1}$）：
$$S_b = S_{b-1} + \phi(K_b)^T V_b$$
$$O_{\text{inter}, b} = \phi(Q_b) S_{b-1}$$

**最终输出**：
$$O_b = O_{\text{intra}, b} + O_{\text{inter}, b}$$

其中：
- 块内使用标准注意力（精确但复杂度为 $O(b^2)$）
- 块间利用累积状态 $S$ 进行线性复杂度的信息传递
- 总复杂度为 $O(n \cdot b)$，当 $b$ 固定时为 $O(n)$

## 技术细节

- **Triton 实现**：整个算法使用 Triton 编写，确保 IO-awareness（即算法对 GPU 内存层次结构有感知，自动优化数据在 HBM、SRAM、寄存器之间的移动）
- **前向和反向传播**：tiling 策略同时应用于前向和反向传播过程，确保训练和推理都能获得效率提升
- **恒定速度**：实验表明，在固定内存消耗下，Lightning Attention-2 在不同序列长度下保持**恒定的训练和推理速度**——这是线性注意力首次在实际中实现这一理论承诺
- **块大小选择**：块大小 $b$ 是一个可调超参数，需要在块内传统注意力的开销和块间线性传递的精度之间取得平衡
- **因果掩码处理**：块内的因果掩码是标准的三角形掩码，块间的因果性通过递归的单向状态传递自然保证

## 影响与应用

- **线性注意力里程碑**：Lightning Attention-2 是第一个在线性注意力实际部署中实现理论计算优势的系统，打破了"线性注意力只在理论上高效"的批评
- **无限序列长度**：理论上支持无限序列长度，实际中序列长度只受 GPU 内存限制（因为状态矩阵的大小是固定的）
- **速度优势**：在速度基准测试中显著优于其他注意力机制
- **开源实现**：代码在 https://github.com/OpenNLPLab/lightning-attention 开源
- **后续影响**：Lightning Attention 的分块策略对后续线性注意力实现（如 [[19_Gated_DeltaNet]]、[[21_KDA_键驱动注意力|KDA]]）的分块算法设计产生了影响

## 与其他技术的关系

- [[19_Gated_DeltaNet]]：同属线性注意力家族，Gated DeltaNet 通过门控 + delta 规则提升记忆精度，Lightning Attention 通过 tiling 策略提升计算效率。两者可以互补
- [[21_KDA_键驱动注意力]]：KDA 的分块算法设计受到了 Lightning Attention 分块思想的影响，但 KDA 使用了更复杂的 DPLR 转移矩阵
- [[9_MHA_多头注意力]]：Lightning Attention-2 的块内计算实际上就是标准注意力，因此它是一种"局部标准注意力 + 全局线性注意力"的混合方案
- [[26_DSA_动态稀疏注意力]]：两种不同的高效注意力路线——Lightning Attention 通过线性化实现 $O(n)$ 复杂度，DSA 通过稀疏化降低实际计算量
- [[27_CSA_HCA]]：DeepSeek-V4 的压缩稀疏注意力，与 Lightning Attention 代表了两种不同的长上下文效率优化思路
- Mamba / SSM：Lightning Attention 与 SSM（状态空间模型）都采用递归状态传递，但 Lightning Attention 保持了注意力的显式 QKV 计算框架
