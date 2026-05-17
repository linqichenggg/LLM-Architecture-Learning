---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Attention, Transformer, Sparse]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/1904.10509"]
related: ["[[9_MHA_多头注意力]]", "[[15_SWA_滑动窗口注意力]]"]
---

# Sparse Attention 稀疏注意力

> **For future Claude**: Sparse Transformer (Child et al., 2019, OpenAI) introduces sparse factorizations of the attention matrix to reduce complexity from O(n^2) to O(n*sqrt(n)). It defines two fixed attention patterns — strided and fixed — that can be combined to ensure every token can attend to every other token in O(1) steps. This enables modeling sequences of length 100K+ and has influenced systems like Longformer, BigBird, and efficient attention implementations.

## 核心思想

Sparse Transformer 的核心创新是**用稀疏因子化替代全连接注意力**，系统性地降低注意力的计算复杂度。

标准 [[9_MHA_多头注意力]] 的问题是复杂度为 $O(n^2)$，当序列长度 n 增大时，计算和内存消耗呈二次增长。Sparse Transformer 的关键洞察是：

1. **全连接注意力是冗余的**：不是所有 token 对之间都需要直接交互
2. **稀疏模式可以覆盖全局信息**：精心设计的稀疏模式可以在 $O(1)$ 步内让任意两个 token 间接交互
3. **两种互补模式**：通过组合 strided（跨步）和 fixed（固定）两种注意力模式，实现完整的全局信息流

最终将注意力复杂度从 $O(n^2)$ 降至 $O(n\sqrt{n})$。

## 关键公式

**标准全连接注意力：**

$$A = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

复杂度：$O(n^2 d)$，其中 n 为序列长度，d 为头维度。

**稀疏注意力：**

对于稀疏模式 $S = \{S_1, \ldots, S_n\}$（其中 $S_i$ 是位置 i 可以关注的位置集合）：

$$A_i = \sum_{j \in S_i} \text{softmax}\left(\frac{q_i^T k_j}{\sqrt{d_k}}\right) v_j$$

**Strided Pattern（跨步模式）：**

位置 i 可以关注：
- 同一块内的所有位置：$\{j : \lfloor j/w \rfloor = \lfloor i/w \rfloor\}$
- 前一块的最后一个位置：$\{j : j \mod w = w-1 \text{ 且 } j < i\}$

其中 $w = \lceil \sqrt{n} \rceil$ 是块大小。

**Fixed Pattern（固定模式）：**

位置 i 可以关注：
- 同一块内的所有位置：$\{j : \lfloor j/w \rfloor = \lfloor i/w \rfloor\}$
- 每隔 w 个位置的"锚点"位置：$\{j : j \mod w = 0 \text{ 且 } j \leq i\}$

**组合模式：**

将 strided 和 fixed 模式在不同的注意力头中交替使用，确保任意两个位置可以通过至多 2 步间接交互。

## 技术细节

**复杂度分析：**

每个位置关注 $O(\sqrt{n})$ 个位置（块内 $\sqrt{n}$ 个 + 块间 $\sqrt{n}$ 个锚点），因此：
- 总计算量：$O(n \cdot \sqrt{n} \cdot d) = O(n^{1.5} d)$
- 内存使用：$O(n \cdot \sqrt{n})$

相比全注意力的 $O(n^2 d)$，这是一个显著的改进。

**Block-Sparse 实现：**

论文提出了高效的块稀疏注意力实现：
- 将注意力矩阵分块，每块大小为 $\sqrt{n} \times \sqrt{n}$
- 只计算非零块，跳过零块
- 利用 GPU 的块矩阵乘法优化

**深层网络架构修改：**
- 采用了改进的初始化策略来训练更深的网络
- 使用了残差连接和层归一化的特殊配置
- 可以训练数百层的网络

**内存重计算（Recomputation）：**

为了节省内存，在反向传播时**重新计算注意力矩阵**而不是存储它们。这用计算换内存，使得更长的序列可以在有限 GPU 内存中训练。

**实验结果：**

在以下任务上达到了当时的 SOTA：
- **Enwik8**（文本建模）：字符级语言模型
- **CIFAR-10**（图像建模）
- **ImageNet-64**（图像建模）

论文展示了生成长度达 100 万 token 序列的可能性，并生成了"全局连贯且多样化的无条件样本"。

## 影响与应用

Sparse Transformer 开创了高效注意力的研究方向：

**直接影响：**
- **Longformer**（[[15_SWA_滑动窗口注意力]]）：借鉴了稀疏注意力的思想，引入滑动窗口+全局注意力
- **BigBird**（Google, 2020）：结合随机注意力+窗口注意力+全局注意力
- **Reformer**（Google, 2020）：使用 LSH（局部敏感哈希）实现稀疏注意力
- **Linformer**（Facebook, 2020）：通过低秩近似实现线性注意力

**工程实现：**
- **Triton** 和 **xFormers** 中的块稀疏注意力实现
- **FlashAttention** 的部分思想来源于 Sparse Transformer 的块稀疏优化
- 影响了后续各种高效注意力库的设计

**应用场景：**
- 长文档理解和生成
- 高分辨率图像生成（如 DALL-E 的部分架构）
- 音频和语音处理（长序列建模）
- DNA/基因组序列建模

## 与其他技术的关系

- [[9_MHA_多头注意力]]：Sparse Attention 是对标准全注意力的稀疏化改造，用固定模式替代全连接
- [[15_SWA_滑动窗口注意力]]：Longformer 的滑动窗口模式可以看作 Sparse Transformer strided pattern 的简化版本——只保留局部窗口，增加全局 token
- 与 [[11_MQA_多查询注意力]] 和 [[12_GQA_分组查询注意力]] 解决的问题不同：MQA/GQA 优化 KV cache（推理效率），Sparse Attention 优化计算复杂度（训练效率和长序列处理）
- [[13_MLA_多潜注意力]] 的低秩压缩思想与 Sparse Attention 的稀疏化思想是两种正交的优化维度——可以组合使用
