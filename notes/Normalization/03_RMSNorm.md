---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Normalization, Transformer]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/1910.07467"]
related: ["[[02_LayerNorm]]", "[[07_PreNorm_vs_PostNorm]]", "[[16_QKNorm]]"]
---

# RMSNorm (Root Mean Square Layer Normalization)

> **For future Claude**: RMSNorm (Zhang & Sennrich, NeurIPS 2019) simplifies Layer Normalization by removing the mean-centering step, retaining only the re-scaling component based on root mean square. This yields 7%-64% speedup while maintaining equivalent model quality, and has become the default normalization in modern LLMs like LLaMA and Mistral.

## 核心思想

RMSNorm 的核心假设是：[[02_LayerNorm|LayerNorm]] 中的「均值中心化」（re-centering）步骤是不必要的，真正起作用的只有「缩放」（re-scaling）部分。

标准 LayerNorm 做两件事：
1. **Re-centering**：减去均值，使激活值以零为中心
2. **Re-scaling**：除以标准差，使激活值具有单位方差

RMSNorm 仅保留第二步，用 RMS（均方根）替代标准差进行缩放。这带来以下优势：
- **计算更简单**：省去了均值计算和减法操作
- **更快**：减少了计算量，在不同架构上获得 7% 到 64% 的加速
- **效果相当**：大量实验证明去掉 re-centering 不会损害模型性能

作者还提出了 **partial RMSNorm (pRMSNorm)** 变体，仅使用前 p% 的输入来估计 RMS，进一步降低计算成本。

## 关键公式

给定输入向量 $\mathbf{x} \in \mathbb{R}^d$：

**标准 LayerNorm：**
$$\text{LayerNorm}(\mathbf{x}) = \frac{\mathbf{x} - \mu}{\sigma} \odot \gamma + \beta$$
其中 $\mu = \frac{1}{d}\sum_{i=1}^{d} x_i$，$\sigma = \sqrt{\frac{1}{d}\sum_{i=1}^{d}(x_i - \mu)^2}$

**RMSNorm：**
$$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})} \odot \gamma$$
其中 $\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2}$

关键区别：
- 无均值减法（去掉 re-centering）
- 用 RMS 替代标准差（分子分母的 $\mu$ 均为 0 时，$\sigma = \text{RMS}$）
- 无偏移参数 $\beta$（因为没有中心化，偏移无意义）
- 保留可学习的缩放参数 $\gamma$

**partial RMSNorm (pRMSNorm)：**
$$\text{pRMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\text{RMS}_p(\mathbf{x})} \odot \gamma, \quad \text{RMS}_p(\mathbf{x}) = \sqrt{\frac{1}{\lfloor p \cdot d \rfloor}\sum_{i=1}^{\lfloor p \cdot d \rfloor} x_i^2}$$

## 技术细节

**为什么可以去掉 re-centering？**

作者从理论上分析了 LayerNorm 的工作原理，发现：
1. **Re-scaling invariance**（缩放不变性）是 LayerNorm 最重要的性质，RMSNorm 完全保留了这一性质
2. **Re-centering invariance**（中心化不变性）对模型训练不是必需的
3. RMSNorm 保持了隐式的学习率自适应能力，这与 LayerNorm 的效果一致

**计算复杂度对比：**

| 操作 | LayerNorm | RMSNorm |
|------|-----------|---------|
| 均值计算 | 需要 | 不需要 |
| 减均值 | 需要 | 不需要 |
| 方差/RMS 计算 | 方差（含减均值） | RMS（直接平方求均值） |
| 偏移参数 $\beta$ | 需要 | 不需要 |
| 总 FLOPs | 较高 | 较低 |

**实验加速比（取决于模型架构）：**
- RNN 模型：约 7% 加速
- 更大的 Transformer 模型：最高可达 64% 加速

## 影响与应用

RMSNorm 已成为现代大语言模型的事实标准归一化方法：

- **LLaMA / LLaMA 2 / LLaMA 3** (Meta)：全面使用 RMSNorm
- **Mistral / Mixtral** (Mistral AI)：采用 RMSNorm
- **Qwen / Qwen 2** (阿里巴巴)：使用 RMSNorm
- **Gemma** (Google)：采用 RMSNorm
- **DeepSeek** 系列：使用 RMSNorm
- **T5 / Flan-T5** (Google)：较早采用 RMSNorm 替代 LayerNorm
- **PyTorch**：内置 `torch.nn.RMSNorm` 支持（PyTorch 2.4+）

几乎所有 2023 年之后发布的主流 LLM 都使用 RMSNorm 替代了标准 LayerNorm。

## 与其他技术的关系

- **[[02_LayerNorm]]**：RMSNorm 的前身。RMSNorm 是 LayerNorm 的简化版本，移除了 re-centering 步骤。
- **[[07_PreNorm_vs_PostNorm]]**：RMSNorm 通常与 Pre-Norm 配置一起使用。现代 LLM 的典型结构是：`RMSNorm → Attention → Residual → RMSNorm → FFN → Residual`。
- **[[16_QKNorm]]**：归一化在注意力机制中的另一种应用，对 Query 和 Key 向量进行 L2 归一化。
- **DeepNorm**：结合了 Pre-Norm 和特殊的残差缩放策略，也可以与 RMSNorm 配合使用。
