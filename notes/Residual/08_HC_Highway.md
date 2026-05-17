---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Residual, HyperConnections, HighwayNetwork, DeepLearning]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2409.19606"]
related: ["[[01_ResNet_RC]]", "[[29_mHC]]", "[[28_AttnResidual]]", "[[LLM_Architecture/00_架构演进总览|架构演进总览]]"]
---

# Hyper-Connections (HC) / Highway Connection

> **For future Claude**: Hyper-Connections (Zhu et al., 2024, DeepSeek) generalizes residual connections by expanding the residual stream from a single dimension to n parallel streams, with trainable connection matrices. It addresses the "seesaw effect" between gradient vanishing and representation collapse inherent in standard residual connections. Key innovation: a (n+1)x(n+1) connection matrix that controls both depth-wise and width-wise information flow, with dynamic variants that adapt to input content.

## 核心思想

Hyper-Connections (HC) 的核心思想是**将残差连接从单一流扩展为多个并行流，并通过可训练的连接矩阵控制信息流动**。

标准残差连接 y = F(x) + x 存在一个固有的"跷跷板效应"（seesaw effect）：
- **梯度消失**：当残差权重太大时，梯度容易爆炸
- **表示坍缩**：当残差权重太小时，信息被恒等映射稀释

HC 通过以下方式解决这个问题：

1. **扩展残差流宽度**：将单一残差流扩展为 n 个并行流，每个流可以携带不同层次的特征
2. **可训练连接矩阵**：用 (n+1)x(n+1) 的矩阵替代固定的权重 1，让网络自主学习最优的连接强度
3. **动态调整**：连接矩阵可以根据输入内容动态调整，实现内容感知的层间信息路由
4. **并行-串行对偶**：通过特定的矩阵初始化，HC 可以退化为串行（标准 Transformer）或并行（如 GPT-J 的并行 Attention+FFN）架构

## 关键公式

**HC 矩阵定义（(n+1) x (n+1)）：**

$$\text{HC} = \begin{bmatrix} 0 & B \\ A_m & A_r \end{bmatrix}$$

展开为：
$$\begin{bmatrix} 0 & \beta_1 & \beta_2 & \cdots & \beta_n \\ \alpha_{1,0} & \alpha_{1,1} & \alpha_{1,2} & \cdots & \alpha_{1,n} \\ \alpha_{2,0} & \alpha_{2,1} & \alpha_{2,2} & \cdots & \alpha_{2,n} \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ \alpha_{n,0} & \alpha_{n,1} & \alpha_{n,2} & \cdots & \alpha_{n,n} \end{bmatrix}$$

**前向传播：**

$$\hat{H} = B^\top \cdot T(H^\top A_m)^\top + A_r^\top H$$

其中 T 是层变换，H 是隐藏状态矩阵。

**深度连接矩阵（DC）和宽度连接矩阵（WC）：**

$$DC = \begin{bmatrix} B \\ \text{diag}(A_r) \end{bmatrix} \in \mathbb{R}^{2 \times n}$$

$$WC = \begin{bmatrix} A_m & A_r \end{bmatrix} \in \mathbb{R}^{n \times (n+1)}$$

**动态 HC（DHC）——基于输入内容调整连接矩阵：**

$$B(H) = s_\beta \cdot \tanh(\bar{H} W_\beta)^\top + B$$

$$A_m(H) = s_\alpha \cdot \tanh(\bar{H} W_m) + A_m$$

$$A_r(H) = s_\alpha \cdot \tanh(\bar{H} W_r) + A_r$$

其中 $\bar{H} = \text{norm}(H)$ 是归一化后的隐藏状态。

**退化为标准残差连接（n=1 时）：**

Pre-Norm 残差连接等价于：
$$\text{HC}_{\text{PreNorm}} = \begin{bmatrix} 0 & 1 \\ 1 & 1 \end{bmatrix}$$

**参数数量：**
- 静态 HC：$|\theta_{SHC}| = n(n+2)$，额外参数 $P = n(n+2) \times 2L$
- 动态 HC：$|\theta_{DHC}| = d_{\text{model}}(n+2) + n(n+2) + 2$

## 技术细节

- **初始化策略**：通过特定的矩阵初始化，HC 可以退化为串行或并行 Transformer 架构
- **串行-并行对偶**：n=2 时，通过不同的 HC 矩阵配置实现串行（标准）或并行（Attention+FFN 同时计算）
- **层重排**：HC 允许网络动态地重新排列层的执行顺序，这在标准残差连接中不可能
- **计算开销**：静态 HC 额外参数约 n(n+2) × 2L，动态 HC 约 d_model × (n+2) × 2L

**关键实验结果（OLMo 系列）：**
- OLMo-1B baseline → DHC×4：loss 从 2.811 降至 2.781，平均准确率从 62.5 升至 63.8
- OLMo-7B baseline → DHC×4：loss 从 2.581 降至 2.559，平均准确率从 70.1 升至 71.0
- MoE OLMoE-1B-7B-DHC×4：收敛速度提升 1.8 倍，ARC-Challenge 提升 6 个点

## 影响与应用

- **DeepSeek 系列模型**：DeepSeek-V2/V3 中采用的残差连接改进方案
- **大规模语言模型预训练**：在 dense 和 sparse（MoE）模型上均有显著提升
- **视觉任务**：效果迁移到视觉任务中
- **启发了 [[29_mHC]]**：HC 的恒等映射问题催生了流形约束版本

## 与其他技术的关系

- **[[01_ResNet_RC]]**：HC 是残差连接的泛化，当 n=1 且矩阵固定时退化为标准残差连接
- **[[29_mHC]]**：改进版 HC，通过流形约束（双重随机矩阵）恢复恒等映射性质，解决 HC 的训练不稳定问题
- **[[28_AttnResidual]]**：另一种改进残差连接的思路，用注意力替代固定/学习的连接权重
- **DenseFormer**：将残差连接的"加法"改为"拼接"，HC 可以看作更一般化的方案
- **[[LLM_Architecture/Normalization/7_PreNorm_vs_PostNorm|PreNorm]]**：HC 的退化形式与 PreNorm 残差连接等价
