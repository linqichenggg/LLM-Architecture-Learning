---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Attention, Transformer, GQA]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2305.13245"]
related: ["[[9_MHA_多头注意力]]", "[[11_MQA_多查询注意力]]", "[[13_MLA_多潜注意力]]"]
---

# GQA 分组查询注意力 (Grouped-Query Attention)

> **For future Claude**: Grouped-Query Attention (GQA) is a generalization of MQA proposed by Ainslie et al. (2023, EMNLP) that divides query heads into G groups, each sharing one KV head. It interpolates between MHA (G=num_heads) and MQA (G=1), achieving near-MHA quality with near-MQA speed. The paper also introduces an efficient "uptraining" method to convert existing MHA checkpoints to GQA using only 5% of original training compute.

## 核心思想

GQA 的核心创新是将 [[11_MQA_多查询注意力]] 的 KV 共享策略**从极端推广为可控的中间方案**。

问题在于：
- [[9_MHA_多头注意力]]：每个头独立 KV → 质量好，但 KV cache 大，推理慢
- [[11_MQA_多查询注意力]]：所有头共享 1 组 KV → 推理快，但质量有损失

GQA 的解决方案是**将 h 个查询头分成 G 组，每组共享一组 KV 头**：
- G = h（组数等于头数）→ 退化为 MHA
- G = 1（只有一组）→ 退化为 MQA
- 1 < G < h → GQA，质量和速度的折中

这种设计让用户可以根据具体需求选择合适的 G 值，在质量-效率曲线上找到最优解。

## 关键公式

**GQA 的注意力计算：**

设有 h 个查询头，分为 G 组。第 g 组包含查询头 $\{h_{g \cdot (h/G)+1}, \ldots, h_{(g+1) \cdot (h/G)}\}$，共享第 g 组的 KV 头：

$$\text{head}_i = \text{Attention}(QW_i^Q, KW_{g(i)}^K, VW_{g(i)}^V)$$

其中 $g(i) = \lfloor i \cdot G / h \rfloor$ 是第 i 个查询头所属的组索引。

**拼接与输出：**

$$\text{GroupedQuery}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O$$

## 技术细节

**Uptraining 方法（从 MHA 转换为 GQA）：**

这是论文的重要贡献之一，避免了从头训练：

1. **结构转换**：将 MHA 模型的 KV 头按 G 分组
2. **Mean Pooling 初始化**：每组的 KV 头通过对组内所有原始 KV 头取均值来初始化，实验表明这优于单头选择或随机初始化
3. **继续预训练**：使用原始预训练配方，仅需额外 **5% 的原始训练步数**

例如 T5 XXL 模型，α=0.05 的 uptraining 约需 600 TPUv3 芯片天。

**实验结果（T5 模型）：**

| 模型 | 推理时间/样本(s) | 平均性能 |
|------|------------------|----------|
| MHA-Large | 0.37 | 46.0 |
| MHA-XXL | 1.51 | 47.2 |
| MQA-XXL | 0.24 | 46.6 |
| **GQA-8-XXL** | **0.28** | **47.1** |

GQA-8 的性能接近 MHA-XXL（47.1 vs 47.2），同时推理速度接近 MQA。从 1 组增加到 8 组仅带来很小的推理开销。

**为什么 Mean Pooling 有效：**
Mean Pooling 保留了组内所有原始头的平均信息，比选择单个头或随机初始化更好地保留了预训练知识。这使得 5% 的 uptraining 就能恢复大部分质量。

## 影响与应用

GQA 已成为当前大语言模型的主流注意力机制：
- **LLaMA 2**（Meta, 2023）：70B 模型采用 GQA
- **LLaMA 3 / 3.1**（Meta, 2024）：全线采用 GQA
- **Mistral 7B / Mixtral**（Mistral AI, 2023-2024）：采用 GQA
- **Qwen 系列**（阿里, 2023-2024）：采用 GQA
- **Gemma**（Google, 2024）：采用 GQA
- **Command R**（Cohere, 2024）：采用 GQA
- **T5 的后续版本**也采用了 GQA

GQA 之所以被广泛采用，是因为它提供了一个**实用的工程折中**：通过选择合适的 G 值，可以在几乎不损失质量的前提下获得接近 MQA 的推理效率。

## 与其他技术的关系

- [[9_MHA_多头注意力]]：GQA 的 G = h 时退化为 MHA，GQA 是 MHA 的泛化
- [[11_MQA_多查询注意力]]：GQA 的 G = 1 时退化为 MQA，GQA 是 MQA 的泛化
- [[13_MLA_多潜注意力]]：MLA 论文指出其 KV cache "等价于 GQA 2.25 组但性能超越 MHA"，表明 MLA 在压缩效率上优于 GQA
- Uptraining 方法使得从已有的 MHA 模型迁移到 GQA 成本很低，这是 GQA 被广泛采用的重要原因
