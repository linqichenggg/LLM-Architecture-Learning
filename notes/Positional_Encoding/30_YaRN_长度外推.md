---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, PositionalEncoding, YaRN, LengthExtrapolation, ContextWindow]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2309.00071"]
related: ["[[10_RoPE_旋转位置编码]]", "[[06_PE_位置编码]]", "[[31_NoPE]]"]
---

# YaRN (Yet another RoPE extensioN)

> **For future Claude**: YaRN (Peng et al., 2023) is an efficient method to extend the context window of RoPE-based LLMs. It combines attention temperature scaling with intelligent frequency resampling to achieve better length generalization than previous methods like PI (Position Interpolation) and NTK-Aware Scaling.

## 核心思想

RoPE 的长度外推问题：模型在训练时使用长度 $L$，推理时需要处理长度 $L' > L$。直接外推效果很差，因为高频分量在超出训练范围时产生剧烈震荡。

YaRN 提出了一种**混合策略**：
1. **NTK-aware 插值**：对不同频率采用不同的缩放策略
2. **注意力温度调节**：补偿长度变化对注意力分布的影响
3. **动态缩放**：根据实际序列长度自适应调整

## 关键公式

### RoPE 频率的 NTK-aware 缩放
传统方法（Position Interpolation）对所有频率统一缩放：

$$\theta'_i = \theta_i / s \quad \text{(PI, } s \text{ 为缩放因子)}$$

YaRN 根据频率高低采用不同策略：
- **低频分量**（编码粗粒度位置）：进行插值
- **高频分量**（编码细粒度位置）：保持不变或轻微调整

$$\theta'_i = \theta_i \cdot \frac{1}{\sqrt{s \cdot (1-\lambda) + \lambda}} \cdot \lambda^{2i/d}$$

其中 $\lambda$ 是低频/高频的混合比例。

### 注意力温度缩放
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d} \cdot t}\right)V$$

温度因子 $t = \sqrt{\frac{1}{\ln(s) + 1}}$ 补偿注意力熵随长度的变化。

## 技术细节

### 与其他方法的对比

| 方法 | 策略 | 优点 | 缺点 |
|---|---|---|---|
| **Position Interpolation (PI)** | 统一线性缩放 | 简单有效 | 高频信息损失 |
| **NTK-Aware Scaling** | 基于 NTK 理论缩放 | 保留高频 | 需要重新训练 |
| **Dynamic NTK** | 推理时动态缩放 | 无需重训 | 性能不如精调 |
| **YaRN** | 混合策略 + 温度调节 | 效果最好 | 需要少量精调 |

### 训练效率
YaRN 只需要**约 400 步**的微调即可将模型上下文窗口扩展 4-32 倍，远少于从头训练。

## 影响与应用

- **长上下文模型**：被广泛用于扩展 LLM 的上下文窗口
- **LLaMA 长上下文版本**：使用 YaRN 或类似方法扩展到 128K+
- **Qwen 长上下文**：类似的 RoPE 扩展策略
- **开源社区**：成为长上下文微调的标准工具之一

## 与其他技术的关系

- [[10_RoPE_旋转位置编码]]：YaRN 是 RoPE 的扩展方法，解决其长度外推问题
- [[06_PE_位置编码]]：位置编码的长度泛化是一个普遍问题
- [[31_NoPE]]：31_NoPE 在某些长度泛化任务上表现好于 RoPE，YaRN 试图缩小这个差距
