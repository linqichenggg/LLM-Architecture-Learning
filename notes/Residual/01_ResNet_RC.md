---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Residual, ResNet, SkipConnection, DeepLearning]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/1512.03385"]
related: ["[[08_HC_Highway]]", "[[29_mHC]]", "[[28_AttnResidual]]", "[[LLM_Architecture/Normalization/7_PreNorm_vs_PostNorm|7_PreNorm_vs_PostNorm]]", "[[LLM_Architecture/00_架构演进总览|架构演进总览]]"]
---

# 残差连接 (Residual Connection, RC) / ResNet

> **For future Claude**: Residual connections, introduced by He et al. (2015, Microsoft Research), solved the vanishing gradient problem in deep networks via the simple formula y = F(x) + x. This enabled training networks with 152+ layers (vs. ~20 before) and won ILSVRC 2015. It became the universal building block of all modern deep learning architectures including Transformers. Core insight: learning residual mappings F(x) = H(x) - x is easier than learning the full mapping H(x).

## 核心思想

残差连接的核心洞察是：**学习残差映射比学习完整映射更容易**。

在传统深度网络中，每一层需要学习一个完整的映射 H(x)。当网络很深时，这个问题变得极难优化——即使增加更多层，训练误差反而会上升（退化问题）。这并非过拟合，而是优化困难。

He et al. 的关键观察是：如果一个恒等映射已经是最优解，那么让网络学习 H(x) = x 比学习 H(x) = 0 更难。因此，与其让网络学习完整映射 H(x)，不如让它学习**残差** F(x) = H(x) - x，然后通过跳跃连接（skip connection）将输入直接加回去：y = F(x) + x。

这样做的好处：
- **梯度高速公路**：梯度可以通过跳跃连接直接回传，不受权重矩阵衰减
- **恒等映射更容易学习**：当不需要改变时，网络只需将 F(x) 学为 0
- **特征复用**：低层特征可以直接传递到高层，无需逐层重新编码

## 关键公式

**基本残差块（Basic Block）：**

$$y = \mathcal{F}(x, \{W_i\}) + x$$

其中 $\mathcal{F}(x, \{W_i\})$ 是需要学习的残差映射，$x$ 是跳跃连接的输入。

**两层残差块的具体形式：**

$$\mathcal{F} = W_2 \cdot \sigma(W_1 \cdot x)$$

其中 $\sigma$ 表示 ReLU 激活，$W_1, W_2$ 是卷积层权重。

**三层瓶颈块（Bottleneck Block）：**

$$\mathcal{F} = W_3 \cdot \sigma(W_2 \cdot \sigma(W_1 \cdot x))$$

结构为：1x1 卷积（降维）→ 3x3 卷积（处理）→ 1x1 卷积（升维）

**维度不匹配时的投影快捷连接：**

$$y = \mathcal{F}(x, \{W_i\}) + W_s \cdot x$$

其中 $W_s$ 是 1x1 卷积，用于调整维度。

## 技术细节

- **网络深度**：ResNet 成功训练了 18/34/50/101/152 层的网络，远超此前约 20 层的极限
- **Basic Block**：用于 ResNet-18 和 ResNet-34，由两个 3x3 卷积层组成
- **Bottleneck Block**：用于 ResNet-50/101/152，通过 1x1 卷积减少计算量
- **Batch Normalization**：每个卷积层后接 BN，但 BN 不在残差分支内
- **参数效率**：Bottleneck 设计使得 152 层 ResNet 的计算量低于 VGG-19
- **训练技巧**：使用 SGD + momentum（0.9），学习率从 0.1 开始逐步衰减

**关键实验结果：**
- 34 层 plain 网络 top-5 错误率：5.71%
- 34 层 ResNet top-5 错误率：4.49%（残差连接带来显著提升）
- 152 层 ResNet 在 ImageNet 上达到 3.57% top-5 错误率
- 赢得 ILSVRC 2015 分类、检测、定位、分割全部冠军

## 影响与应用

残差连接是深度学习历史上影响最大的架构创新之一：

**计算机视觉：**
- ResNet 及其变体（ResNeXt, SE-ResNet, Res2Net）
- 目标检测（Faster R-CNN, YOLO 系列）
- 语义分割（DeepLab, U-Net）
- 生成模型（GAN, Diffusion Model 中的 U-Net）

**自然语言处理 / Transformer：**
- 每个 Transformer block 中的残差连接是核心组件
- BERT, GPT 系列, T5, LLaMA 等所有 Transformer 模型
- 与 [[LLM_Architecture/Normalization/7_PreNorm_vs_PostNorm|2_LayerNorm]] 配合使用

**语音 / 音频：**
- Wav2Vec, Whisper 等语音模型

**核心影响**：残差连接使得"深度"真正成为深度学习的优势，而非负担。

## 与其他技术的关系

- **[[08_HC_Highway]]**：Highway Connection 是残差连接的前身，引入了门控机制，但参数更多且训练更复杂
- **[[29_mHC]]**：改进的 Highway Connection，用流形约束恢复恒等映射性质
- **[[28_AttnResidual]]**：用注意力机制替代固定权重的残差累加，实现选择性的层间信息聚合
- **DenseNet**：将残差连接的"加法"改为"拼接"，进一步复用特征
- **[[LLM_Architecture/Normalization/7_PreNorm_vs_PostNorm|PreNorm vs PostNorm]]**：残差连接的位置和归一化的配合方式
