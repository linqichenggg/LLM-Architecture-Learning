---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Attention, Transformer, MLA, DeepSeek]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2405.04434"]
related: ["[[9_MHA_多头注意力]]", "[[11_MQA_多查询注意力]]", "[[12_GQA_分组查询注意力]]"]
---

# MLA 多潜注意力 (Multi-head Latent Attention)

> **For future Claude**: Multi-head Latent Attention (MLA) is a novel attention mechanism introduced in DeepSeek-V2 (2024) that compresses the KV cache into a low-rank latent vector rather than sharing or reducing KV heads. MLA achieves 93.3% KV cache reduction versus standard MHA while maintaining stronger performance, with inference throughput 5.76x higher. The key technique is joint low-rank compression of keys and values into a shared latent space, plus an "absorbed attention" trick that eliminates explicit KV reconstruction during inference.

## 核心思想

MLA 的核心创新是**低秩 KV 联合压缩**，从根本上改变了注意力机制的缓存策略。

之前的思路是减少 KV 头的数量：
- [[12_GQA_分组查询注意力]]：减少 KV 头数到 G 组
- [[11_MQA_多查询注意力]]：减少到 1 组 KV

MLA 则采取了完全不同的路径——**不减少头数，而是将 KV 压缩到低维潜在空间**：

1. **联合压缩**：将 K 和 V 通过一个共享的下投影矩阵压缩为一个低维潜在向量 $c_t^{KV}$
2. **按需重建**：在计算注意力时，通过上投影矩阵从潜在向量恢复 K 和 V
3. **吸收注意力**：推理时可以将上投影矩阵吸收到 Q 和 O 的投影中，无需显式重建 KV

这种方法同时保持了 MHA 的表达能力和极低的缓存开销。

## 关键公式

**下投影（压缩）：**

$$c_t^{KV} = W^{DKV} h_t$$

其中 $c_t^{KV} \in \mathbb{R}^{d_c}$，$W^{DKV} \in \mathbb{R}^{d_c \times d}$，$d_c \ll d_h \times n_h$。

**上投影（重建）：**

$$k_t^C = W^{UK} c_t^{KV}, \quad v_t^C = W^{UV} c_t^{KV}$$

其中 $W^{UK}, W^{UV} \in \mathbb{R}^{(d_h \times n_h) \times d_c}$。

**查询压缩（可选，减少训练时激活内存）：**

$$c_t^Q = W^{DQ} h_t, \quad q_t^C = W^{UQ} c_t^Q$$

**解耦 RoPE（位置编码兼容性）：**

由于直接对压缩后的 K 应用 RoPE 会破坏吸收注意力的条件，MLA 引入了专门的位置编码分支：

$$q_{t,i}^R = \text{RoPE}(W^{QR} c_t^Q), \quad k_t^R = \text{RoPE}(W^{KR} h_t)$$

最终 Q 和 K 由非位置和位置两部分拼接而成：

$$q_{t,i} = [q_{t,i}^C; q_{t,i}^R], \quad k_{t,i} = [k_{t,i}^C; k_t^R]$$

**注意力计算：**

$$o_{t,i} = \sum_j \text{Softmax}\left(\frac{q_{t,i}^T k_{j,i}}{\sqrt{d_h + d_h^R}}\right) v_{j,i}^C$$

## 技术细节

**KV Cache 对比：**

| 机制 | 每 token 的 KV Cache | 表达能力 |
|------|----------------------|----------|
| [[9_MHA_多头注意力\|MHA]] | $2 \times n_h \times d_h \times l$ | 强 |
| [[12_GQA_分组查询注意力\|GQA]] | $2 \times n_g \times d_h \times l$ | 中 |
| [[11_MQA_多查询注意力\|MQA]] | $2 \times d_h \times l$ | 弱 |
| **MLA** | $(d_c + d_h^R) \times l \approx \frac{9}{2} d_h \times l$ | **更强** |

**DeepSeek-V2 的具体配置：**
- $d_c = 512 = 4 \times 128$（潜在维度）
- $d_h = 128$（每头维度）
- $n_h = 128$（头数）
- $d_h^R = 64 = d_h / 2$（解耦 RoPE 维度）
- KV cache 等价于 GQA 仅 2.25 组，但性能更强

**吸收注意力技巧（Absorbed Attention）：**

这是 MLA 的关键推理优化。在推理时：
- $W^{UK}$ 可以被吸收到 $W^Q$ 中：$W_Q' = W^{UK^T} W^Q$
- $W^{UV}$ 可以被吸收到 $W^O$ 中：$W_O' = W^{UV} W^O$

这意味着推理时**不需要显式地从潜在向量重建 K 和 V**，直接用压缩后的 $c_t^{KV}$ 就能完成注意力计算，进一步节省计算。

**RoPE 兼容性问题与解决方案：**

如果直接对压缩后的 K 应用 RoPE，$W^{UK}$ 会与位置相关的 RoPE 矩阵耦合，无法被吸收到 $W^Q$ 中。解决方案是"解耦 RoPE"——为位置信息单独维护一个小维度的向量 $k_t^R$，这个向量需要额外缓存但维度很小（$d_h^R = 64$）。

**性能数据：**
- KV cache 减少 93.3%（对比 DeepSeek 67B）
- 训练成本节省 42.5%
- 最大生成吞吐量提升 5.76 倍
- MMLU 准确率 78.5（仅 21B 激活参数）

## 影响与应用

MLA 目前主要由 DeepSeek 系列模型采用：
- **DeepSeek-V2**（2024）：首个采用 MLA 的模型，236B 总参数 / 21B 激活
- **DeepSeek-V2.5 / V2.5-1210**
- **DeepSeek-V3**（2024）：671B 总参数 / 37B 激活
- **DeepSeek-R1**（2025）：推理增强模型

MLA 展示了一种不同于 KV 头共享的 KV cache 优化范式，通过低秩压缩实现了"更强的表达能力 + 更小的缓存"这一看似矛盾的目标。

## 与其他技术的关系

- [[9_MHA_多头注意力]]：MLA 保持了 MHA 的多头结构（128 头），但用低秩压缩替代了显式 KV 缓存
- [[12_GQA_分组查询注意力]]：MLA 的 KV cache "等价于 GQA 2.25 组"，但性能更强，因为低秩压缩比简单头共享保留了更多信息
- [[11_MQA_多查询注意力]]：MQA 通过共享头牺牲表达能力换取效率；MLA 通过压缩不牺牲表达能力
- MLA 的 absorbed attention 技巧与 LoRA 等低秩适配方法有概念上的相似性——都利用了权重矩阵的低秩结构
