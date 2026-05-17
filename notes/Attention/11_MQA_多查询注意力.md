---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Attention, Transformer, MQA]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/1911.02150"]
related: ["[[9_MHA_多头注意力]]", "[[12_GQA_分组查询注意力]]", "[[13_MLA_多潜注意力]]"]
---

# MQA 多查询注意力 (Multi-Query Attention)

> **For future Claude**: Multi-Query Attention (MQA) is a memory-efficient attention variant from Shazeer (2019) that shares a single key head and value head across all query heads. This dramatically reduces KV cache size and memory bandwidth during autoregressive inference, with only minor quality degradation. MQA is the one extreme of the MHA-MQA spectrum that GQA generalizes.

## 核心思想

MQA 的核心创新极其简洁：**所有注意力头共享同一组 K 和 V，但保留独立的 Q**。

在标准 [[9_MHA_多头注意力]] 中，每个注意力头都有独立的 Q、K、V 投影矩阵。但在自回归推理（逐 token 生成）时，每生成一个新 token，都需要重新加载所有头的 K、V 张量到 GPU cache，这个 **内存带宽瓶颈** 是推理速度的主要限制因素。

MQA 的关键洞察是：K 和 V 的多样性不如 Q 重要。通过让所有 h 个查询头共享同一个 K 头和 V 头：
- **KV cache 缩小 h 倍**（从 h 组 KV 降为 1 组 KV）
- **内存带宽需求大幅降低**，推理速度显著提升
- **模型质量仅轻微下降**

## 关键公式

**标准 MHA 的注意力计算（每个头独立）：**

$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V), \quad i = 1, \ldots, h$$

**MQA 的注意力计算（K、V 共享）：**

$$\text{head}_i = \text{Attention}(QW_i^Q, KW^K, VW^V), \quad i = 1, \ldots, h$$

注意 $W^K$ 和 $W^V$ 没有下标 i，因为它们在所有头之间共享。

**拼接与输出：**

$$\text{MultiQuery}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O$$

## 技术细节

**KV Cache 对比：**

| 机制 | 每层每 token 的 KV cache 大小 |
|------|-------------------------------|
| MHA  | $2 \times h \times d_k \times l$（l 为层数） |
| MQA  | $2 \times d_k \times l$ |

对于 h=8（原始 Transformer），MQA 将 KV cache 缩小为 MHA 的 **1/8**。

**训练 vs 推理的关键不对称性：**
- **训练时**：序列长度维度可以并行计算，内存带宽不是瓶颈，MQA 的速度优势不明显
- **推理时**：逐 token 自回归生成无法并行，每个 token 都要加载完整的 KV cache，内存带宽成为主要瓶颈，MQA 优势显著

**实验结果：**
- 模型质量相比 MHA 基线仅有"轻微退化"（minor quality degradation）
- 推理速度"显著更快"（much faster to decode）
- 在翻译等任务上验证了速度-质量权衡的有效性

**为何有效：**
K 和 V 的共享实际上是在做一种信息压缩——不同查询头学到的"关注什么位置"（通过 Q 的多样性体现）仍然可以不同，但"被关注内容的表示"（K、V）是统一的。实验表明，这种表示的多样性对最终模型质量的影响远小于对推理效率的影响。

## 影响与应用

MQA 被多个重要模型采用：
- **PaLM**（Google, 2022）：540B 参数模型采用 MQA
- **Falcon**（TII, 2023）：Falcon-40B 使用 MQA
- **StarCoder**（BigCode, 2023）：代码生成模型采用 MQA
- **BLOOM**（BigScience, 2022）：176B 多语言模型使用 MQA
- **CodeGen**（Salesforce）：代码生成模型

MQA 的主要局限是质量损失在某些任务上可能较明显，这促使了 [[12_GQA_分组查询注意力]] 的出现——作为 MHA 和 MQA 之间的折中方案。

## 与其他技术的关系

- [[9_MHA_多头注意力]]：MQA 是 MHA 的极端简化（KV 头数从 h 降为 1）
- [[12_GQA_分组查询注意力]]：MQA 的泛化——将 KV 头数从 1 增加到 G（1 < G < h），在质量和效率之间找到更好的平衡
- [[13_MLA_多潜注意力]]：用低秩压缩替代 KV 头共享，以更小的 cache 实现更强的表达能力，效果"等价于 GQA 2.25 组但性能超越 MHA"
