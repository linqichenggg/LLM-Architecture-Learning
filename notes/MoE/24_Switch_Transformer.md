---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, MoE, Sparse, Scaling, T5]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2101.03961"]
related: ["[[23_MoE_混合专家]]", "[[25_DeepSeekMoE]]", "[[Transformer]]"]
---

# Switch Transformer

> **For future Claude**: This paper (Fedus et al., 2021) simplified MoE routing to top-1 selection, making trillion-parameter models practical. It solved training instability in MoE and demonstrated up to 7x pre-training speedup over dense T5 models. A critical milestone that proved sparse models can be both simple and stable, directly enabling modern production MoE systems.

## 核心思想

Switch Transformer 的核心贡献是将 MoE 的路由机制极大简化——从传统的 Top-K 路由简化为**仅选择 1 个专家（Top-1 Routing）**。这一看似激进的简化带来了三个关键优势：

1. **简化路由逻辑**：每个 token 只被路由到一个专家，降低了通信开销和实现复杂度
2. **提高计算效率**：减少了门控计算和专家输出合并的开销
3. **提升训练稳定性**：通过简化路由决策，减少了训练中的不稳定性

此外，论文解决了 MoE 训练中的三大历史障碍：**模型复杂度高、通信成本大、训练不稳定**。最终在 T5 架构上实现了高达 7 倍的预训练加速。

## 关键公式

### 1. Switch 路由函数（Top-1 Routing）

对于输入 token 的隐状态 $x$，路由权重计算为：

$$
p = \text{Softmax}(x \cdot W_r)
$$

其中 $W_r \in \mathbb{R}^{d \times n}$，$n$ 是专家数量。token 被分配给概率最高的专家：

$$
i = \arg\max(p)
$$

专家输出为：

$$
y = p_i \cdot E_i(x)
$$

注意输出会乘以路由概率 $p_i$，这是与原始 MoE 的一个关键区别。

### 2. 容量因子（Capacity Factor）

每个专家在一个 batch 中最多处理的 token 数量为：

$$
C = \text{round}\left(\frac{T}{N} \times \text{CF}\right)
$$

- $T$ 是 batch 中的总 token 数
- $N$ 是专家数量
- CF 是容量因子（Capacity Factor），默认为 1.0

当 CF = 1.0 时，负载恰好均匀分配。CF > 1.0 允许一定程度的不均衡，CF < 1.0 则强制截断。

### 3. 辅助负载均衡损失（Auxiliary Load Balancing Loss）

$$
L_{balance} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \cdot P_i
$$

其中：
- $f_i = \frac{1}{T} \sum_{j=1}^{T} \mathbb{1}[\arg\max(p_j) = i]$ — 分配给专家 $i$ 的 token 比例
- $P_i = \frac{1}{T} \sum_{j=1}^{T} p_{j,i}$ — 所有 token 对专家 $i$ 的平均路由概率
- $\alpha$ 是辅助损失权重，论文中设为 0.01
- $N$ 是专家数量（乘以 $N$ 是为了在不同专家数量下保持损失量级一致）

## 技术细节

### 架构设计

- 基于 **T5 架构（Encoder-Decoder）**，将 FFN 层替换为 MoE 层
- 仅在 **Encoder 和 Decoder 的每两层中的一层** 使用 MoE（交替使用 MoE 和 Dense FFN）
- 每个专家是一个标准的 FFN（两层全连接 + GeLU 激活）

### 模型配置

| 模型 | 参数量 | 专家数 | 层数 | 隐层维度 | 注意力头 |
|---|---|---|---|---|---|
| T5-Base (dense) | 220M | - | 12 | 768 | 12 |
| Switch-Base | ~2B | 128 | 12 | 768 | 12 |
| Switch-Large | ~7B | 128 | 24 | 1024 | 16 |
| Switch-XXL | ~1.6T | 128 | 24 | 4096 | 64 |
| Switch-C (1571B) | 1.57T | 2048 | 32 | 4096 | 64 |

### 解决训练不稳定

MoE 模型训练不稳定的主要原因是路由决策的离散性（argmax 操作不可微）。Switch Transformer 的解决方案：

1. **选择性精度（Selective Precision）**：门控计算使用 float32，专家计算使用 bfloat16
2. **更小的初始化**：使用更小的权重初始化范围
3. **Top-1 简化**：减少路由决策的复杂度

### 专家并行（Expert Parallelism）

- 专家分布在不同的设备上
- 使用 **All-to-All 通信** 实现 token 在设备间的分发和收集
- 容量因子控制缓冲区大小，避免通信瓶颈

### 训练细节

- 预训练数据：**C4（Colossal Clean Crawled Corpus）**
- 使用 AdaFactor 优化器
- 预训练 256K 步，batch size 1M tokens
- 支持 bfloat16 训练（解决了传统 MoE 的数值不稳定问题）

## 实验结果

### 预训练速度

- Switch-Base 相比 T5-Base，在相同计算资源下达到 **7 倍预训练加速**
- Switch-XXL 达到 **4 倍加速**（相比 T5-XXL）
- 在相同的推理 FLOPs 下，Switch 模型显著优于对应的 Dense 模型

### 下游任务

- 在 **SuperGLUE** 基准上取得 SOTA 结果
- 在 **SQuAD** 问答任务上表现优异
- 在摘要、翻译等多个 NLP 任务上验证了通用性

### 多语言扩展

- **M-Switch**（多语言版本）在 101 种语言上训练
- 在所有 101 种语言上均超越了 mT5-Base
- 低资源语言获益最大

### 效率分析

- 专家数量增加时，性能持续提升（到 128-256 专家后趋于饱和）
- 容量因子 CF=1.25 是一个较好的平衡点
- 更大的容量因子（如 2.0）会浪费计算，更小的（如 0.5）则会丢弃太多 token

## 影响与应用

Switch Transformer 是将 MoE 从研究推向生产的关键一步：

- **GLaM**（Google, 2021）：1.2T 参数 MoE 语言模型，基于 Switch 的设计
- **ST-MoE**（Google, 2022）：进一步优化 MoE 训练稳定性
- **Mixtral 8x7B**（Mistral, 2024）：采用类似的 Top-K 路由策略
- **Grok**（xAI, 2024）：据传使用 MoE 架构
- **多语言模型**：M-Switch 证明了 MoE 在多语言场景下的优势

## 与其他技术的关系

- [[23_MoE_混合专家]] — 本文的直接前身，Switch 是对其路由机制的简化
- [[25_DeepSeekMoE]] — 在 Switch 的 Top-1 基础上引入更细粒度的专家设计
- [[Transformer]] — Switch 基于 T5 架构，是 Transformer 的 MoE 变体
- [[9_MHA_多头注意力]] — Switch 保留了标准的多头注意力机制
- [[分布式训练]] — Expert Parallelism 和 All-to-All 通信是关键基础设施
- [[混合精度训练]] — bfloat16 训练是解决 MoE 不稳定性的关键手段
