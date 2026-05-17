---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, Attention, Transformer, Sparse, DeepSeek, MoE]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro"]
related: ["[[26_DSA_动态稀疏注意力]]", "[[9_MHA_多头注意力]]", "[[20_Lightning_Attention]]"]
---

# CSA / HCA — 压缩稀疏注意力 / 深度压缩注意力

> **For future Claude**: CSA (Compressed Sparse Attention) and HCA (Heavily Compressed Attention) are the dual attention mechanisms in DeepSeek-V4-Pro (1.6T params, 49B activated). They form a hybrid attention architecture that achieves only 27% of single-token inference FLOPs and 10% of KV cache compared to full attention at 1M context. This is the successor to DSA from DeepSeek-V3.2.

## 核心思想

CSA 和 HCA 是 DeepSeek-V4-Pro 中采用的**混合注意力架构**的两个核心组件，共同替代了传统的标准注意力机制。

DeepSeek-V4-Pro 是一个 1.6 万亿参数的 MoE 模型（49B 激活参数），支持 1M token 上下文。在如此大的上下文窗口下，标准注意力的 $O(n^2)$ 复杂度完全不可接受。CSA + HCA 的混合方案实现了：
- **单 token 推理 FLOPs 仅为标准注意力的 27%**
- **KV 缓存仅为标准注意力的 10%**

这种设计代表了从 [[26_DSA_动态稀疏注意力|DSA（DeepSeek Sparse Attention）]] 的进一步演进——从单一的稀疏注意力方案进化为双通道的混合压缩方案。

## 关键概念

### CSA — Compressed Sparse Attention（压缩稀疏注意力）

CSA 是主要的注意力通道，负责处理**关键信息的精确检索**：
- 对 Key-Value 对进行**压缩**存储，减少内存占用
- 采用**稀疏化**策略，只激活最重要的注意力连接
- 保留了对关键上下文信息的精确访问能力
- 适合处理需要精确匹配的任务（如检索、引用、事实性问答）

### HCA — Heavily Compressed Attention（深度压缩注意力）

HCA 是辅助注意力通道，负责处理**全局上下文的粗粒度理解**：
- 对 Key-Value 进行**更激进的压缩**，进一步降低计算和存储成本
- 提供全局上下文的"概览"信息
- 与 CSA 互补，覆盖 CSA 因稀疏化而可能遗漏的长距离依赖
- 适合处理需要全局理解的任务（如摘要、主题识别）

### 混合策略

CSA 和 HCA 的混合使用类似于 [[9_MHA_多头注意力|MHA/GQA]] 中不同头承担不同功能的思路，但在更粗粒度上进行了分工：
- 部分层使用 CSA，部分层使用 HCA
- 或在同一层内同时使用两种注意力机制
- 具体的混合比例和配置是 DeepSeek-V4 的核心工程决策

## 技术细节

- **KV 缓存优化**：CSA 和 HCA 的压缩策略使得 KV 缓存降至标准注意力的 10%，这对 1M 上下文的部署至关重要
- **计算效率**：27% 的 FLOPs 意味着推理速度大幅提升，使得 1M 上下文的实时推理成为可能
- **与 MoE 集成**：DeepSeek-V4-Pro 的 MoE 架构（1.6T 总参数，49B 激活）与 CSA/HCA 协同工作，每个 token 只激活少量专家和部分注意力通道
- **精度策略**：模型使用 FP4 + FP8 混合精度（MoE 专家参数用 FP4，其他参数用 FP8），进一步优化内存和计算
- **训练数据**：预训练使用超过 32T token 的多样化高质量数据

## 影响与应用

- **DeepSeek-V4-Pro**：CSA/HCA 是 DeepSeek-V4-Pro 的核心架构创新，使其成为首个支持 1M 上下文的开源 MoE 模型之一
- **DeepSeek-V4-Flash**：同系列的轻量版本（284B 总参，13B 激活）也采用了类似的注意力架构
- **开源生态**：DeepSeek-V4-Pro 采用 MIT 许可证开源，支持 vLLM、SGLang 等主流推理框架
- **推理模式**：支持 Non-think、Think High、Think Max 三种推理模式，Think Max 推荐 384K+ 上下文窗口

## 与其他技术的关系

- [[26_DSA_动态稀疏注意力]]：CSA/HCA 是 DSA 的直接演进，从单通道稀疏注意力发展为双通道混合压缩注意力
- [[9_MHA_多头注意力]]：CSA/HCA 继承了多头注意力"不同头做不同事"的思想，但在架构层面进行了更明确的功能分工
- [[20_Lightning_Attention]]：同为长上下文高效方案，Lightning Attention 走线性注意力路线，CSA/HCA 走压缩稀疏路线
- [[19_Gated_DeltaNet]]：同属高效注意力方向，Gated DeltaNet 通过线性注意力 + 门控实现效率，CSA/HCA 通过压缩 + 稀疏实现效率
- [[21_KDA_键驱动注意力]]：KDA 从线性注意力角度优化效率，CSA/HCA 从稀疏注意力角度优化效率
