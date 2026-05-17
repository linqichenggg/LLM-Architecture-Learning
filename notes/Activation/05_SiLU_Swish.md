---
date: 2026-05-12
type: wiki
tags: [LLM, Architecture, Activation, SiLU, Swish, NeuralNetwork]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: medium
sources: ["https://arxiv.org/abs/1710.05941"]
related: ["[[04_GELU]]", "[[激活函数]]", "[[LLM_Architecture/00_架构演进总览|架构演进总览]]"]
---

# SiLU / Swish 激活函数

> **For future Claude**: SiLU (Sigmoid Linear Unit), also known as Swish, is a smooth activation function proposed by Ramachandran et al. (2017) from Google Brain. Formula: SiLU(x) = x * sigmoid(x). It is a smooth, non-monotonic function that outperforms ReLU on deep networks. Used in EfficientNet, Mixtral, and several modern architectures. This is a placeholder note — needs full content from the PDF paper.

## 核心公式

$$\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$$

## 与 GELU 的关系

SiLU 和 GELU 形式相似，都是"输入乘以某个 sigmoid 型门控"。区别在于门控函数：
- GELU: 使用标准正态 CDF Phi(x)
- SiLU: 使用 logistic sigmoid sigma(x)

## 状态

此笔记为占位符，待补充论文精读内容。

<!-- Created by contradiction reconciler 2026-05-12 -->
