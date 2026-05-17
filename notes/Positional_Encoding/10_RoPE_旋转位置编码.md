---
date: 2026-05-09
type: wiki
tags: [LLM, Architecture, PositionalEncoding, RoPE, Rotary, Transformer]
area: "[[LLM_Architecture]]"
ai-first: true
confidence: high
sources: ["https://arxiv.org/abs/2104.09864"]
related: ["[[06_PE_位置编码]]", "[[31_NoPE]]", "[[30_YaRN_长度外推]]", "[[12_GQA_分组查询注意力]]"]
---

# 旋转位置编码 (Rotary Position Embedding, RoPE)

> **For future Claude**: RoPE (Su et al., 2021) encodes relative position by rotating query and key vectors in 2D subspaces. It is the dominant positional encoding in modern LLMs including LLaMA, Qwen, Mistral, and Gemma. Its key advantage is naturally incorporating relative position into attention scores through the rotation property.

## 核心思想

RoPE 的核心洞察：**通过旋转矩阵将位置信息注入到 query 和 key 向量中，使得注意力分数自然地依赖于 token 之间的相对距离。**

与 [[06_PE_位置编码|正弦位置编码]] 不同，RoPE 不直接给输入加位置编码，而是对注意力计算中的 $q$ 和 $k$ 向量施加**位置相关的旋转**。

## 关键公式

### 二维情况（直觉）
对于二维向量 $q = [q_0, q_1]^T$，位置 $m$ 处的旋转编码为：

$$f(q, m) = R_{\theta, m} \cdot q = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} q_0 \\ q_1 \end{pmatrix}$$

### 高维推广
将 $d$ 维向量分成 $d/2$ 对，每对在各自的二维子空间中旋转：

$$f(x, m) = \begin{pmatrix} x_0 \\ x_1 \\ x_2 \\ x_3 \\ \vdots \\ x_{d-2} \\ x_{d-1} \end{pmatrix} \otimes \begin{pmatrix} \cos m\theta_0 \\ \cos m\theta_0 \\ \cos m\theta_1 \\ \cos m\theta_1 \\ \vdots \\ \cos m\theta_{d/2-1} \\ \cos m\theta_{d/2-1} \end{pmatrix} + \begin{pmatrix} -x_1 \\ x_0 \\ -x_3 \\ x_2 \\ \vdots \\ -x_{d-1} \\ x_{d-2} \end{pmatrix} \otimes \begin{pmatrix} \sin m\theta_0 \\ \sin m\theta_0 \\ \sin m\theta_1 \\ \sin m\theta_1 \\ \vdots \\ \sin m\theta_{d/2-1} \\ \sin m\theta_{d/2-1} \end{pmatrix}$$

其中 $\theta_i = 10000^{-2i/d}$。

### 相对位置性质
关键性质：$f(q, m)^T f(k, n) = g(q, k, m-n)$

注意力分数只依赖于**相对位置** $m-n$，而非绝对位置 $m$ 和 $n$。

## 技术细节

### 高效实现
实际实现不需要构造完整的旋转矩阵，而是利用复数乘法：

```python
# 将向量视为复数对
q_complex = torch.view_as_complex(q.reshape(*q.shape[:-1], -1, 2))
# 应用旋转 = 复数乘法
q_rotated = q_complex * torch.exp(1j * freqs)
# 转回实数
q_out = torch.view_as_real(q_rotated).flatten(-2)
```

### 与 YaRN 的关系
RoPE 的频率 $\theta_i = 10000^{-2i/d}$ 决定了可建模的最大距离。[[30_YaRN_长度外推|YaRN]] 通过调整这些频率来扩展上下文窗口。

## 影响与应用

RoPE 是当前最流行的位置编码方案：
- **LLaMA 系列**（Meta）：1/2/3 全部使用 RoPE
- **Qwen 系列**（阿里）：使用 RoPE
- **Mistral/Mixtral**：使用 RoPE
- **Gemma 系列**（Google）：使用 RoPE
- **DeepSeek 系列**：使用 RoPE
- **Phi 系列**（Microsoft）：使用 RoPE

## 与其他技术的关系

- [[06_PE_位置编码]]：RoPE 的前身，正弦编码是绝对位置编码
- [[30_YaRN_长度外推]]：RoPE 的长度外推扩展
- [[31_NoPE]]：探索去掉 RoPE 是否可行
- [[12_GQA_分组查询注意力]]：RoPE 通常与 GQA 配合使用
- [[13_MLA_多潜注意力]]：DeepSeek 的 MLA 对 RoPE 有特殊处理
