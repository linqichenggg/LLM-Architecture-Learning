---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Activation, GELU, Gaussian, NeuralNetwork]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/1606.08415"]
related: ["[[05_SiLU_Swish]]", "[[ReLU]]", "[[ELU]]", "[[LLM_Architecture/00_架构演进总览|架构演进总览]]"]
---

# GELU (Gaussian Error Linear Unit)

> **For future Claude**: GELU is a probabilistic activation function proposed by Hendrycks & Gimpel (2016) that weights inputs by their Gaussian CDF value rather than applying a hard threshold like ReLU. It became the default activation in BERT, GPT-2/3, and most modern transformer architectures. Core formula: GELU(x) = x * Phi(x).

## 核心思想

GELU 的核心创新在于将激活函数从确定性的门控（如 ReLU 的二值判断）转变为**概率性的软门控**。

传统 ReLU 的逻辑是：输入大于 0 则保留，否则丢弃（硬门控）。GELU 的逻辑是：输入越有可能大于 0（在标准正态分布中越处于右侧），被保留的概率越大（软门控）。

具体来说，GELU 将输入乘以其在标准高斯分布下的累积分布函数（CDF）值。这意味着：
- 非常大的正输入（如 x=3）几乎完全保留（Phi(3) ≈ 0.999）
- 非常大的负输入（如 x=-3）几乎完全丢弃（Phi(-3) ≈ 0.001）
- 接近 0 的输入被平滑地缩放，而非像 ReLU 那样产生突变

这种平滑性使得 GELU 在训练过程中产生更好的梯度流，避免了 ReLU 在 x=0 处的不可微分问题。

## 关键公式

**精确形式：**

$$\text{GELU}(x) = x \cdot \Phi(x) = x \cdot \frac{1}{2}\left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$$

其中 $\Phi(x)$ 是标准正态分布的累积分布函数，$\text{erf}$ 是误差函数。

**erf 近似（常用于实现）：**

$$\text{GELU}(x) \approx 0.5x\left[1 + \tanh\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715x^3\right)\right)\right]$$

**Sigmoid 近似：**

$$\text{GELU}(x) \approx x \cdot \sigma(1.702x)$$

其中 $\sigma$ 是 sigmoid 函数。这个近似在某些硬件上计算更高效。

**与 ReLU 的对比：**
- ReLU: $f(x) = x \cdot \mathbf{1}\{x > 0\}$ — 硬二值门控
- GELU: $f(x) = x \cdot \Phi(x)$ — 连续概率门控

## 技术细节

- **非单调性**：GELU 在约 x = -0.17 处有一个局部最小值，这与 ReLU 的单调递增不同
- **可微性**：GELU 处处可微（除了精确形式需要 erf 函数），梯度更平滑
- **计算开销**：精确形式比 ReLU 慢，但近似形式（tanh 或 sigmoid 版本）开销可接受
- **初始化兼容性**：与 He 初始化等标准初始化方法兼容

## 影响与应用

GELU 被以下主要模型和框架广泛采用：

- **BERT**（2018）：首次大规模采用 GELU 的 Transformer 模型
- **GPT-2 / GPT-3 / GPT-4**：OpenAI 的系列语言模型
- **ViT**（Vision Transformer）：视觉 Transformer 架构
- **LLaMA / LLaMA-2 / LLaMA-3**：Meta 的开源语言模型
- **几乎所有现代 Transformer 架构**都默认使用 GELU
- **PyTorch**：`torch.nn.GELU()`
- **TensorFlow**：`tf.keras.activations.gelu()`

## 与其他技术的关系

- **[[05_SiLU_Swish]]**：Swish/SiLU 是另一个平滑激活函数，形式类似（x * sigmoid(x)），两者在实践中性能接近
- **ReLU**：GELU 的前身，硬门控激活函数
- **ELU**：另一个改进 ReLU 的激活函数，但 GELU 在 Transformer 中表现更好
- **[[LLM_Architecture/Normalization/7_PreNorm_vs_PostNorm|PreNorm]]**：GELU 通常与 PreNorm 架构配合使用
