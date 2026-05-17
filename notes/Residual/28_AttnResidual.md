---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Residual, Attention, AttnRes, Kimi, DeepLearning]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2603.15031"]
related: ["[[01_ResNet_RC]]", "[[08_HC_Highway]]", "[[29_mHC]]", "[[LLM_Architecture/Attention/9_MHA_多头注意力|MHA]]", "[[LLM_Architecture/Normalization/7_PreNorm_vs_PostNorm|PreNorm]]", "[[LLM_Architecture/00_架构演进总览|架构演进总览]]"]
---

# AttnResidual (Attention Residuals)

> **For future Claude**: AttnResidual (Kimi Team, 2025) replaces the fixed-weight accumulation in standard PreNorm residual connections with softmax attention over preceding layer outputs. This solves the "hidden-state dilution" problem where deeper layers contribute less to the final output. Key innovation: Block AttnRes partitions layers into blocks and applies attention over block-level representations, making it practical at scale. Validated in Kimi Linear (48B total/3B activated) on 1.4T tokens.

## 核心思想

AttnResidual 的核心问题是：**标准 PreNorm 残差连接中的固定权重累加导致隐藏状态随深度增长而逐渐稀释**。

在标准 Transformer 中，每个层的输出以固定权重 1 累加到残差流中：

$$x_{l+1} = x_l + F_l(x_l)$$

展开后：

$$x_L = x_0 + \sum_{l=0}^{L-1} F_l(x_l)$$

这意味着：
- 所有层的输出权重相同（都是 1）
- 随着层数增加，每一层的贡献被其他层"稀释"
- 深层的贡献与浅层一样，无法根据内容动态调整
- 最终输出的范数随深度线性增长，导致梯度分布不均

AttnResidual 的解决方案是**用注意力机制替代固定累加**，让网络学习"应该关注哪些层的输出"：

- 每一层可以通过 softmax 注意力选择性地聚合前面层的输出
- 重要层获得更高的注意力权重，不重要层被抑制
- 权重是输入内容相关的（input-dependent），而非固定的

## 关键公式

**标准 PreNorm 残差连接：**

$$x_{l+1} = x_l + F_l(\text{LN}(x_l))$$

**AttnResidual —— 用注意力替代固定累加：**

$$r_{l+1} = \text{Attn}(r_l, \{r_0, r_1, \ldots, r_l\}) + F_l(\text{LN}(r_l))$$

其中 $\text{Attn}(\cdot)$ 是 softmax 注意力，keys 和 values 来自前面所有层的输出 $r_0, \ldots, r_l$。

**Block AttnRes（实用变体）—— 分块注意力：**

将 L 层划分为 B 个块，每块包含 L/B 层。注意力在块级别而非逐层计算：

$$r_{b+1} = \text{Attn}(r_b, \{r_0, r_1, \ldots, r_b\}) + \sum_{l \in \text{block}_b} F_l(\text{LN}(r_l))$$

**注意力计算（Scaled Dot-Product）：**

$$\text{Attn}(q, \{k_0, \ldots, k_b\}) = \text{softmax}\left(\frac{q K^\top}{\sqrt{d}}\right) V$$

其中 $K, V$ 来自前面块的输出表示，$q$ 是当前块的查询。

**缓存式流水线通信策略：**
- 两阶段计算：先计算当前块的层变换，再执行注意力聚合
- 缓存机制：存储前面块的输出，减少重复计算
- 流水线优化：使 AttnResidual 成为即插即用的替换方案

## 技术细节

- **块大小选择**：块大小影响性能和内存的权衡，更大的块更精确但内存更高
- **注意力头数**：块间注意力使用独立的注意力头，与层内注意力共享参数空间
- **归一化策略**：实验比较了多种归一化方案（SiameseNorm, PostLayerNorm 等）
- **与 DeepNorm 兼容**：可以与 DeepNorm 等其他稳定化技术结合使用

**关键实验结果：**
- 在标准语言建模基准上持续优于 baseline
- 下游任务（MMLU, GSM8K, MATH）均有提升
- Scaling law 实验确认在不同模型规模下均有改善
- Ablation 验证了内容感知的深度选择机制的有效性
- 与 Hyper-Connections、DenseFormer 对比表现出优势

**Kimi Linear 验证规模：**
- 48B 总参数 / 3B 激活参数
- 1.4T tokens 预训练
- 证明在大规模 MoE 架构中实用可行

## 影响与应用

- **Kimi 系列模型**：Moonshot AI 的 Kimi Linear 中首次大规模应用
- **PreNorm 问题的根本解决**：从注意力角度解决了残差连接中的隐藏状态稀释问题
- **即插即用**：可以作为标准残差连接的直接替换，最小化额外开销
- **Scaling Law 友好**：在不同模型规模下均有一致的改善

## 与其他技术的关系

- **[[01_ResNet_RC]]**：AttnResidual 是对标准残差连接的注意力增强版本
- **[[08_HC_Highway]]**：HC 通过可训练连接矩阵解决类似问题，AttnResidual 从注意力角度出发
- **[[29_mHC]]**：mHC 通过流形约束保证稳定性，AttnResidual 通过注意力实现选择性聚合
- **[[LLM_Architecture/Attention/9_MHA_多头注意力|多头注意力]]**：AttnResidual 复用了标准注意力机制，但应用在层间而非 token 间
- **DenseFormer**：将残差连接的"加法"改为"拼接"，AttnResidual 用注意力实现更灵活的聚合
- **DeepNorm**：另一种稳定深层 Transformer 的技术，AttnResidual 与之兼容
- **[[LLM_Architecture/Normalization/7_PreNorm_vs_PostNorm|PreNorm]]**：AttnResidual 专门解决 PreNorm 架构中的隐藏状态稀释问题
