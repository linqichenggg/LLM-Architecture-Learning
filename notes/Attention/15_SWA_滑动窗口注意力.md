---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Attention, Transformer, SWA, Longformer]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2004.05150"]
related: ["[[9_MHA_多头注意力]]", "[[14_Sparse_Attention]]"]
---

# SWA 滑动窗口注意力 (Sliding Window Attention)

> **For future Claude**: Sliding Window Attention (SWA) is the core attention mechanism in Longformer (Beltagy et al., 2020, Allen AI) that replaces full quadratic attention with a local sliding window of fixed size w around each token. Combined with task-specific global attention tokens, it achieves linear O(n) complexity while handling documents of thousands of tokens. SWA is a drop-in replacement for standard self-attention and has been adopted in Mistral 7B and other efficient long-context models.

## 核心思想

SWA 的核心创新是**用固定大小的局部窗口限制注意力范围**，将二次复杂度降为线性。

标准 [[9_MHA_多头注意力]] 中，每个 token 都要关注序列中的所有其他 token。SWA 的关键洞察是：

1. **局部性假设**：对于大多数 token，最重要的上下文信息来自相邻位置
2. **有限窗口足够**：每个 token 只需关注固定窗口大小 w 内的 token 就能捕获局部模式
3. **全局信息补充**：对于需要全局理解的任务（如分类），指定少数"全局注意力" token 让它们关注所有位置
4. **信息传播**：通过多层堆叠，局部窗口的间接信息传播可以覆盖任意长度——L 层窗口大小 w 的注意力等效于覆盖 $L \times w$ 的感受野

## 关键公式

**局部滑动窗口注意力：**

对于位置 i，其注意力范围限制在窗口 $[i - w/2, i + w/2]$ 内：

$$\text{SWA}(q_i, K, V) = \sum_{j=i-w/2}^{i+w/2} \text{softmax}\left(\frac{q_i^T k_j}{\sqrt{d_k}}\right) v_j$$

其中 w 是窗口大小。

**全局注意力（Global Attention）：**

对于选定的全局 token 集合 G（如 [CLS] token、问题 token 等）：

$$\text{GlobalAttn}(q_i, K, V) = \sum_{j=1}^{n} \text{softmax}\left(\frac{q_i^T k_j}{\sqrt{d_k}}\right) v_j, \quad i \in G$$

全局 token 可以关注所有位置，所有位置也可以关注全局 token。

**组合注意力模式：**

每个 token 的最终注意力是局部和全局注意力的组合：

$$a_{ij} = \begin{cases} \text{local\_attn}(q_i, k_j) & \text{if } |i-j| \leq w/2 \\ \text{global\_attn}(q_i, k_j) & \text{if } i \in G \text{ 或 } j \in G \\ 0 & \text{otherwise} \end{cases}$$

## 技术细节

**复杂度分析：**

| 注意力类型 | 时间复杂度 | 空间复杂度 |
|-----------|-----------|-----------|
| 标准 MHA | $O(n^2 d)$ | $O(n^2)$ |
| SWA（局部） | $O(n \cdot w \cdot d) = O(n)$ | $O(n \cdot w)$ |
| SWA + 全局 | $O(n \cdot w + |G| \cdot n) = O(n)$ | $O(n \cdot w + |G| \cdot n)$ |

当 w 和 |G| 为常数时，整体复杂度为 **O(n)** —— 线性复杂度。

**窗口大小的影响：**
- 较大的 w：捕获更广泛的上下文，但计算量增大
- 较小的 w：更高效，但可能丢失远距离信息
- 通常 w = 512 或 1024 是实验中的常用值
- 通过多层堆叠，有效感受野 = w × L（L 为层数）

**膨胀滑动窗口（Dilated Sliding Window）：**

类似膨胀卷积，SWA 可以使用膨胀步长 d：

$$\text{DilatedSWA}(q_i, K, V) = \sum_{j \in \{i - \frac{w}{2}d, \ldots, i - d, i, i + d, \ldots, i + \frac{w}{2}d\}} \text{softmax}\left(\frac{q_i^T k_j}{\sqrt{d_k}}\right) v_j$$

不同层使用不同的膨胀步长，可以不增加计算量的情况下扩大感受野。

**全局 token 的选择策略：**

不同任务使用不同的全局 token：
- **分类任务**：[CLS] token 设置为全局
- **问答任务**：问题中的所有 token 设置为全局
- **摘要任务**：文档开头的若干 token 设置为全局

**高效实现：**

论文使用了自定义 CUDA kernel 来实现块稀疏注意力操作，包括：
- 块对角矩阵用于局部窗口
- 列稀疏矩阵用于全局 token
- 利用矩阵分块避免显式构造完整的注意力矩阵

**实验结果：**

- **字符级语言建模**（text8, enwik8）：与全注意力性能相当
- **长文档分类**：在多个长文档基准上一致超越 RoBERTa
- **WikiHop**：达到 SOTA
- **TriviaQA**：达到 SOTA
- **arXiv 摘要**：通过 Longformer-Encoder-Decoder (LED) 架构实现

## 影响与应用

SWA 被广泛应用于长上下文模型：

**直接采用：**
- **Mistral 7B**（Mistral AI, 2023）：采用滑动窗口注意力，窗口大小 4096
- **Mistral Large / Mixtral**：继续使用 SWA
- **Longformer** 系列模型
- **LED**（Longformer-Encoder-Decoder）：用于长文档摘要

**影响的架构：**
- **Gemma 2**（Google, 2024）：部分层使用滑动窗口注意力
- **Phi-3**（Microsoft, 2024）：采用滑动窗口注意力
- **Yi**（零一万物, 2024）：部分层使用 SWA
- **Jamba**（AI21, 2024）：混合 SWA 和全注意力

**与其他技术的组合：**
- SWA 常与全注意力层交替使用（如 Mistral 每 3 层用一次全注意力）
- 可与 [[11_MQA_多查询注意力]] 或 [[12_GQA_分组查询注意力]] 组合使用
- Ring Attention 等分布式方案基于 SWA 实现超长上下文

## 与其他技术的关系

- [[9_MHA_多头注意力]]：SWA 是 MHA 的 drop-in 替代，将全连接改为局部窗口
- [[14_Sparse_Attention]]：SWA 的局部窗口思想与 Sparse Transformer 的 strided pattern 密切相关——可以看作只保留局部块的简化版本
- [[12_GQA_分组查询注意力]]：Mistral 等模型同时使用 SWA + GQA，在注意力模式和 KV cache 两个维度同时优化
- [[13_MLA_多潜注意力]]：MLA 优化 KV cache 存储，SWA 优化注意力计算模式——两种正交的优化可以组合
- SWA 的多层信息传播特性意味着浅层捕获局部模式，深层捕获更远距离的依赖，这与卷积网络的层次化特征提取有相似之处
