---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, SSM, Mamba, LinearComplexity, SelectiveSSM]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2312.00752"]
related: ["[[18_Mamba_2]]", "[[22_Mamba_3]]", "[[9_MHA_多头注意力]]", "[[19_Gated_DeltaNet]]", "[[20_Lightning_Attention]]"]
---

# Mamba: 选择性状态空间模型

> **For future Claude**: Mamba (Gu & Dao, 2023) is a selective state space model that achieves linear-time sequence modeling, offering an alternative to Transformer's quadratic attention. Its key innovation is making SSM parameters input-dependent (selective), enabling content-aware reasoning while maintaining linear complexity. It has inspired a new class of non-Transformer architectures.

## 核心思想

Mamba 解决了传统 SSM（状态空间模型）的**核心矛盾**：
- **线性 SSM**（如 S4）：高效但无法进行内容感知的选择性推理
- **注意力机制**：强大的内容感知能力但二次复杂度

Mamba 的解决方案：**选择性状态空间模型**——让 SSM 的参数随输入内容动态变化。

## 关键公式

### 传统 SSM
连续时间形式：
$$h'(t) = Ah(t) + Bx(t)$$
$$y(t) = Ch(t) + Dx(t)$$

离散化后：
$$h_t = \bar{A}h_{t-1} + \bar{B}x_t$$
$$y_t = Ch_t$$

### Mamba 的选择性机制
关键创新：**让 $B$、$C$、$\Delta$（离散化步长）成为输入的函数**：

$$B_t = \text{Linear}_B(x_t)$$
$$C_t = \text{Linear}_C(x_t)$$
$$\Delta_t = \text{softplus}(\text{Linear}_\Delta(x_t))$$

这意味着：
- **选择性遗忘**：模型可以根据内容决定遗忘多少历史信息
- **选择性记忆**：模型可以选择性地将重要信息写入状态
- **选择性输出**：模型可以根据内容决定从状态中读取什么

## 技术细节

### 硬件感知算法
Mamba 的一个关键贡献是**硬件感知的并行扫描算法**：
- 避免将完整状态矩阵 materialization 到 HBM
- 利用 SRAM 进行高效计算
- 实现了与 Transformer 相当的实际速度

### 架构设计
Mamba 块的设计：
```
输入 x
├── 线性投影 (扩展维度)
├── 1D 卷积 (局部特征)
├── SiLU 激活
├── 选择性 SSM (核心)
├── 门控乘法
└── 线性投影 (恢复维度)
输出 y
```

### 复杂度对比

| 操作 | Transformer | Mamba |
|---|---|---|
| 训练 | $O(L^2 D)$ | $O(L D N)$ |
| 推理 | $O(L D)$ per token | $O(D N)$ per token |
| 内存 | $O(L^2)$ KV cache | $O(D N)$ 状态 |

其中 $L$ 是序列长度，$D$ 是隐藏维度，$N$ 是状态维度。

## 影响与应用

- **Mamba 系列模型**：多个团队基于 Mamba 构建了纯 SSM 语言模型
- **混合架构**：Jamba（AI21）等模型混合使用 Mamba 和注意力层
- **长序列处理**：线性复杂度使其在超长序列上具有优势
- **多模态扩展**：Vision Mamba（ViM）等将 Mamba 应用于视觉

## 局限性

1. **信息检索能力**：在需要精确回忆特定 token 的任务上弱于注意力
2. **上下文学习**：ICL 能力不如 Transformer
3. **状态容量有限**：固定大小的状态可能成为信息瓶颈

## 与其他技术的关系

- [[18_Mamba_2]]：揭示了 SSM 与注意力的对偶关系
- [[22_Mamba_3]]：最新演进版本
- [[9_MHA_多头注意力]]：Mamba 的主要对比对象和替代方案
- [[19_Gated_DeltaNet]]：另一种线性注意力方法，与 Mamba 有相似的设计理念
- [[20_Lightning_Attention]]：高效线性注意力的另一种实现
