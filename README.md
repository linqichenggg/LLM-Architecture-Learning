# LLM Architecture Learning Roadmap

> A structured learning path for **31 landmark papers** on Large Language Model architecture, organized into 4 phases with curated reading notes.

**31 PDFs + 31 Study Notes** covering every major architectural component of modern LLMs.

---

## Architecture Overview

Modern LLM architectures can be understood through these core components:

```
┌─────────────────────────────────────────────────────────┐
│                    LLM Architecture                      │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
│  │ Positional│  │ Normali- │  │Activation│              │
│  │ Encoding  │  │ zation   │  │ Function │              │
│  │ PE/RoPE   │  │ LN/RMS   │  │ GELU/SiLU│              │
│  └──────────┘  └──────────┘  └──────────┘              │
│                                                         │
│  ┌──────────────────────────────────────┐              │
│  │           Attention                   │              │
│  │  MHA → MQA → GQA → MLA              │              │
│  │  Sparse / SWA / DSA                  │              │
│  │  Linear: DeltaNet / Lightning        │              │
│  └──────────────────────────────────────┘              │
│                                                         │
│  ┌──────────────────┐  ┌──────────────────┐            │
│  │  SSM / Mamba      │  │  MoE             │            │
│  │  Linear complexity│  │  Sparse activation│           │
│  └──────────────────┘  └──────────────────┘            │
│                                                         │
│  ┌──────────────────────────────────────┐              │
│  │           Residual Connections        │              │
│  │  ResNet RC → HC → mHC → AttnResidual │              │
│  └──────────────────────────────────────┘              │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## Repo Structure

```
LLM-Architecture-Learning/
├── README.md                  ← You are here
├── papers/                    # Original PDFs (31 papers)
│   ├── Residual/              # ResNet, HyperConnections, AttnResidual
│   ├── Normalization/         # LayerNorm, RMSNorm, PreNorm, QKNorm
│   ├── Activation/            # GELU, SiLU/Swish
│   ├── Positional_Encoding/   # Sinusoidal PE, RoPE, YaRN, NoPE
│   ├── Attention/             # MHA, MQA, GQA, MLA, Sparse, SWA, DSA, KDA
│   ├── SSM/                   # Mamba 1/2/3
│   └── MoE/                   # Sparsely Gated, Switch, DeepSeekMoE
└── notes/                     # Study notes for each paper
    └── (same structure as papers/)
```

---

## Paper Index

### Phase 1: Foundation Components (Week 1-2)

| # | Paper | Authors | Notes |
|---|-------|---------|-------|
| 1 | [ResNet: Deep Residual Learning](papers/Residual/01_ResNet_Deep_Residual_Learning.pdf) | He et al., 2015 | [Notes](notes/Residual/01_ResNet_RC.md) |
| 2 | [Layer Normalization](papers/Normalization/02_Layer_Normalization.pdf) | Ba et al., 2016 | [Notes](notes/Normalization/02_LayerNorm.md) |
| 3 | [RMSNorm](papers/Normalization/03_RMSNorm.pdf) | Zhang & Sennrich, 2019 | [Notes](notes/Normalization/03_RMSNorm.md) |
| 4 | [GELU](papers/Activation/04_GELU.pdf) | Hendrycks & Gimpel, 2016 | [Notes](notes/Activation/04_GELU.md) |
| 5 | [SiLU/Swish Activation](papers/Activation/05_SiLU_Swish_Activation.pdf) | Ramachandran et al., 2017 | [Notes](notes/Activation/05_SiLU_Swish.md) |
| 6 | [Sinusoidal Positional Encoding](papers/Positional_Encoding/06_PE_Attention_Is_All_You_Need.pdf) | Vaswani et al., 2017 | [Notes](notes/Positional_Encoding/06_PE_位置编码.md) |
| 7 | [PreNorm vs PostNorm](papers/Normalization/07_PreNorm_vs_PostNorm.pdf) | Xiong et al., 2020 | [Notes](notes/Normalization/07_PreNorm_vs_PostNorm.md) |
| 8 | [HyperConnections](papers/Residual/08_HC_HyperConnections.pdf) | Zhu et al., 2024 | [Notes](notes/Residual/08_HC_Highway.md) |

### Phase 2: Attention Mechanisms (Week 3-4)

| # | Paper | Authors | Notes |
|---|-------|---------|-------|
| 9 | *Same as #6 (MHA is in the Transformer paper)* | Vaswani et al., 2017 | [Notes](notes/Attention/9_MHA_多头注意力.md) |
| 10 | [RoFormer: RoPE](papers/Positional_Encoding/10_RoFormer_RoPE.pdf) | Su et al., 2021 | [Notes](notes/Positional_Encoding/10_RoPE_旋转位置编码.md) |
| 11 | [MQA: Multi-Query Attention](papers/Attention/11_MQA_Fast_Transformer_Decoding.pdf) | Shazeer, 2019 | [Notes](notes/Attention/11_MQA_多查询注意力.md) |
| 12 | [GQA: Grouped-Query Attention](papers/Attention/12_GQA_Grouped_Query_Attention.pdf) | Ainslie et al., 2023 | [Notes](notes/Attention/12_GQA_分组查询注意力.md) |
| 13 | [MLA: Multi-head Latent Attention](papers/Attention/13_MLA_DeepSeek_V2.pdf) | DeepSeek, 2024 | [Notes](notes/Attention/13_MLA_多潜注意力.md) |
| 14 | [Sparse Transformer](papers/Attention/14_Sparse_Transformer.pdf) | Child et al., 2019 | [Notes](notes/Attention/14_Sparse_Attention.md) |
| 15 | [Longformer: Sliding Window Attention](papers/Attention/15_SWA_Longformer.pdf) | Beltagy et al., 2020 | [Notes](notes/Attention/15_SWA_滑动窗口注意力.md) |
| 16 | [QKNorm](papers/Normalization/16_QKNorm_Transformer_Linear_Time.pdf) | Henry et al., 2020 | [Notes](notes/Normalization/16_QKNorm.md) |

### Phase 3: Efficient Sequence Modeling (Week 5-6)

| # | Paper | Authors | Notes |
|---|-------|---------|-------|
| 17 | [Mamba: Selective SSM](papers/SSM/17_Mamba_Selective_SSM.pdf) | Gu & Dao, 2023 | [Notes](notes/SSM/17_Mamba.md) |
| 18 | [Mamba 2: State Space Duality](papers/SSM/18_Mamba2_State_Space_Duality.pdf) | Dao & Gu, 2024 | [Notes](notes/SSM/18_Mamba_2.md) |
| 19 | [Gated DeltaNet](papers/Attention/19_Gated_DeltaNet.pdf) | Yang et al., 2024 | [Notes](notes/Attention/19_Gated_DeltaNet.md) |
| 20 | [Lightning Attention](papers/Attention/20_Lightning_Attention.pdf) | Qin et al., 2024 | [Notes](notes/Attention/20_Lightning_Attention.md) |
| 21 | [KDA: Kimi Delta Attention](papers/Attention/21_KDA_Kimi_Delta_Attention.pdf) | Moonshot AI, 2025 | [Notes](notes/Attention/21_KDA_键驱动注意力.md) |
| 22 | [Mamba 3](papers/SSM/22_Mamba3.pdf) | 2026 | [Notes](notes/SSM/22_Mamba_3.md) |

### Phase 4: Scaling & Frontiers (Week 7-8)

| # | Paper | Authors | Notes |
|---|-------|---------|-------|
| 23 | [MoE: Sparsely Gated](papers/MoE/23_MoE_Sparsely_Gated.pdf) | Shazeer et al., 2017 | [Notes](notes/MoE/23_MoE_混合专家.md) |
| 24 | [Switch Transformer](papers/MoE/24_Switch_Transformer.pdf) | Fedus et al., 2021 | [Notes](notes/MoE/24_Switch_Transformer.md) |
| 25 | [DeepSeekMoE](papers/MoE/25_DeepSeekMoE.pdf) | DeepSeek, 2024 | [Notes](notes/MoE/25_DeepSeekMoE.md) |
| 26 | [DSA: Dynamic Sparse Attention](papers/Attention/26_DSA_Dynamic_Sparse_Attention.pdf) | DeepSeek, 2024 | [Notes](notes/Attention/26_DSA_动态稀疏注意力.md) |
| 27 | [CSA/HCA: DeepSeek-V4](papers/Attention/27_CSA_HCA_DeepSeek_V4.pdf) | DeepSeek, 2025 | [Notes](notes/Attention/27_CSA_HCA.md) |
| 28 | [AttnResidual](papers/Residual/28_AttnResidual.pdf) | Kimi Team, 2025 | [Notes](notes/Residual/28_AttnResidual.md) |
| 29 | [Manifold HyperConnections](papers/Residual/29_mHC_Manifold_HyperConnections.pdf) | Xie et al., 2025 | [Notes](notes/Residual/29_mHC.md) |
| 30 | [YaRN: Length Extrapolation](papers/Positional_Encoding/30_YaRN_Length_Extrapolation.pdf) | Peng et al., 2023 | [Notes](notes/Positional_Encoding/30_YaRN_长度外推.md) |
| 31 | [NoPE: No Position Encoding](papers/Positional_Encoding/31_NoPE_Position_Encoding.pdf) | Kazemnejad et al., 2023 | [Notes](notes/Positional_Encoding/31_NoPE.md) |

### Supplementary

| Paper | Notes |
|-------|-------|
| [Gemma2 Sliding Window Attention](papers/Attention/Gemma2_SWA.pdf) | — |

---

## Evolution Timeline

### Positional Encoding
**Sinusoidal PE (2017) → RoPE (2021) → YaRN (2023) → NoPE (2023)**

### Normalization
**LayerNorm (2016) → RMSNorm (2019) + Pre-Norm (2020) + QKNorm (2020)**

### Attention
**MHA (2017) → MQA (2019) → GQA (2023) → MLA (2024)**  
**Full Attn → Sparse (2019) → SWA (2020) → DSA (2024) → CSA/HCA (2025)**  
**Linear Attention: Gated DeltaNet (2024) → Lightning Attn (2024) → KDA (2025)**

### SSM
**Mamba (2023) → Mamba 2 (2024) → Mamba 3 (2026)**

### MoE
**Sparsely Gated (2017) → Switch (2021) → DeepSeekMoE (2024)**

### Activation
**ReLU → GELU (2016) → SiLU/Swish (2017)**

### Residual
**ResNet RC (2015) → HyperConnections (2024) → Manifold HC (2025) → AttnResidual (2025)**

---

## Typical Model Architecture Choices

| Model | Pos. Encoding | Normalization | Attention | FFN | Residual |
|-------|--------------|---------------|-----------|-----|----------|
| GPT-2 | Learned PE | LayerNorm (Post) | MHA | GELU | RC |
| BERT | Learned PE | LayerNorm | MHA | GELU | RC |
| LLaMA 2 | RoPE | RMSNorm (Pre) | GQA | SiLU + SwiGLU | RC |
| Qwen2 | RoPE | RMSNorm (Pre) | GQA | SiLU + SwiGLU | RC |
| Mistral | RoPE | RMSNorm (Pre) | GQA + SWA | SiLU + SwiGLU | RC |
| DeepSeek-V2 | RoPE | RMSNorm (Pre) | MLA | SiLU + SwiGLU | RC |
| DeepSeek-V3 | RoPE | RMSNorm (Pre) | MLA + MoE | SiLU + SwiGLU | RC |
| Gemma2 | RoPE | RMSNorm (Pre) | GQA + SWA | GELU | RC |

---

## Reading Method

### Pass 1: Skim (30 min/paper)
- Read **Abstract, Introduction, Conclusion** only
- Goal: One sentence — "What problem does this paper solve?"

### Pass 2: Deep Read (2-3 hours/paper)
- Read the **Method** section end-to-end
- Derive the core formulas by hand
- Goal: Can explain the method to someone else

### Pass 3: Critical Read (1 hour/paper)
- Re-read **Related Work** and **Discussion**
- Understand: What came before? What came after?
- Goal: Can articulate this paper's position in the evolution

---

## Checkpoints

### After Phase 1
- [ ] Can draw a Transformer block diagram with all components labeled
- [ ] Can explain why each component exists
- [ ] Can explain why $y = F(x) + x$ works

### After Phase 2
- [ ] Can derive $\text{Attention}(Q,K,V) = \text{softmax}(QK^T/\sqrt{d})V$
- [ ] Can explain MHA → MQA → GQA → MLA evolution
- [ ] Can calculate KV cache size for a given model
- [ ] Can explain how RoPE encodes relative position

### After Phase 3
- [ ] Can write the SSM state equation $h_t = Ah_{t-1} + Bx_t$
- [ ] Can compare Transformer vs Mamba vs Linear Attention complexity
- [ ] Can explain Mamba's "selective" mechanism
- [ ] Can explain why Mamba-2 says "Transformers are SSMs"

### After Phase 4
- [ ] Can explain MoE routing and load balancing
- [ ] Can articulate DeepSeek's core innovations
- [ ] Can compare length extrapolation methods
- [ ] Can describe current frontiers in LLM architecture

### Final
- [ ] Can design a modern LLM architecture from scratch, justifying every choice
- [ ] Can compare LLaMA vs Qwen vs DeepSeek architecture differences
- [ ] Can evaluate a new paper's contributions and limitations

---

## Study Pace

| Week | Phase | Papers | Daily Time |
|------|-------|--------|------------|
| Week 1-2 | Foundation Components | 8 | 2-3 hrs |
| Week 3-4 | Attention Mechanisms | 8 | 3-4 hrs |
| Week 5-6 | Efficient Sequence Modeling | 6 | 3-4 hrs |
| Week 7-8 | Scaling & Frontiers | 9 | 2-3 hrs |

**Total: ~8 weeks, 2-4 hours/day**

---

## Star History

If you find this useful, please give it a star!

---

*Based on research as of May 2026. Continuously updated.*
