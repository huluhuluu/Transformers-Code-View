---
title: "Qwen3 代码阅读: Attention 机制"
date: 2026-04-03T13:00:00+08:00
lastmod: 2026-04-03T13:00:00+08:00
draft: false
description: "以 Qwen3 为例解读 Transformers 中不同注意力机制的实现"
slug: "transformers-attention"
tags: ["transformers", "qwen3"]
categories: ["source_code"]
comments: true
math: true
---

# Qwen3 代码阅读: Attention 机制

本文以 Qwen3 为例，深入解读 Transformers 库中注意力机制的源码实现。我们将从最基础的数学公式出发，逐步深入到 GQA、RoPE、QK Norm 等进阶特性，并剖析 FlashAttention-2 与 SDPA 的底层调度逻辑。

## 1. 注意力计算基础

### 1.1 Scaled Dot-Product Attention

<!-- IMAGE: 用 matplotlib 画一个 8x8 的 Causal Attention Weight 热力图 (heatmap)。上三角为 0 (黑色)，下三角为彩色权重值。标题: "Causal Attention Mask"。保存为 causal-mask.png -->

注意力机制的核心是利用 Query 与 Key 的相似度对 Value 进行加权。其标准数学定义如下：
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

**为何需要 $\sqrt{d_k}$ 缩放？**
在 `head_dim` 较大时，点积结果容易出现极大值，导致 Softmax 进入饱和区，梯度几乎消失。缩放因子能将点积结果控制在均值为 0、方差为 1 的分布范围内。

在 PyTorch 中的基础 Eager 实现如下：

```python
import torch
import torch.nn.functional as F
import math

def basic_attention(query, key, value, mask=None, dropout_p=0.0):
    # 输入形状: [batch, num_heads, seq_len, head_dim]
    head_dim = query.size(-1)
    
    # 1. 计算点积相似度
    # Matmul: [B, H, L, D] @ [B, H, D, L] -> [B, H, L, L]
    attn_scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(head_dim)
    
    # 2. 应用因果掩码 (Causal Mask)
    # 下三角矩阵，上三角填充负无穷，防止当前位看到未来位
    if mask is not None:
        attn_scores = attn_scores + mask
        
    # 3. Softmax 归一化
    # 结果为 Attention Weight 矩阵，表示每个 token 对其他 token 的注意力权重
    attn_weights = F.softmax(attn_scores, dim=-1, dtype=torch.float32)
    
    # 4. 训练时的 Dropout
    if dropout_p > 0.0:
        attn_weights = F.dropout(attn_weights, p=dropout_p)
    
    # 5. 加权求和输出
    # [B, H, L, L] @ [B, H, L, D] -> [B, H, L, D]
    output = torch.matmul(attn_weights, value)
    
    return output, attn_weights
```

## 2. Qwen3Attention 结构剖析

Qwen3 并非简单套用 Transformer 原型，它在投影层和位置编码上做了大量优化。

### 2.1 线性投影与维度映射
Qwen3Attention 在初始化阶段定义了四个关键线性层：

```python
# 初始化代码 (modeling_qwen2.py 风格)
self.q_proj = nn.Linear(config.hidden_size, config.num_heads * config.head_dim, bias=config.attention_bias)
self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * config.head_dim, bias=config.attention_bias)
self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * config.head_dim, bias=config.attention_bias)
self.o_proj = nn.Linear(config.num_heads * config.head_dim, config.hidden_size, bias=config.attention_bias)
```

**维度映射逻辑：**
- `q_proj`: 隐藏层维度（如 4096）映射到 32 个 Q 头（每头 128 维）。
- `k_proj` / `v_proj`: 隐藏层映射到 8 个 KV 头。
- `o_proj`: 将所有头的输出合并后映射回隐藏层维度。

### 2.2 RoPE (旋转位置编码)

![RoPE 旋转位置编码直觉](rope.png "Q 和 K 向量按位置角度旋转后，点积只取决于相对距离")

<!-- IMAGE: 请将上方图片保存为 rope.png。参考来源: https://towardsdatascience.com/rope-clearly-explained/ -->

RoPE 是目前 LLM 的标配。它通过旋转变换将绝对位置信息注入到相对位置关系中。

```python
class Qwen3RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=1000000):
        super().__init__()
        # 计算旋转频率
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len_cached = max_position_embeddings
        
    def forward(self, x, seq_len=None):
        # 预计算 cos 和 sin
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    # position_ids: [batch, seq_len]
    cos = cos[position_ids].unsqueeze(1) # [B, 1, L, D]
    sin = sin[position_ids].unsqueeze(1) # [B, 1, L, D]
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

Qwen3 的 `base` (theta) 通常设定为 1,000,000，这使得高频分量衰减极慢，支持高达 128k 甚至更长的上下文。

### 2.3 QK Norm (稳定性核心)
为了应对大模型的训练不稳定性，Qwen3 借鉴了部分 ViT 和其他前沿 LLM 的设计，对 Q 和 K 应用了 RMSNorm。

```python
class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

# 在 Attention Forward 中使用
query_states = self.q_norm(query_states)
key_states = self.k_norm(key_states)
```

## 3. GQA (Grouped Query Attention)

### 3.1 为什么需要 GQA？

![MHA vs GQA vs MQA 对比图](gqa-comparison.png "Multi-head / Grouped-query / Multi-query Attention 对比")

<!-- IMAGE: 请将上方图片保存为 gqa-comparison.png 放到本文同目录下。参考来源: GQA 原始论文 (Ainslie et al., 2023), Fig. 3 -->

- **MHA**: KV Cache 随 Batch Size 和序列长度线性增加，显存开销巨大。
- **MQA**: 多个 Q 头共享一个 KV 头，显存极低但模型表现下降明显。
- **GQA**: 介于两者之间，将 Q 分组，每组共享一个 KV 头。

**Qwen3-8B 内存数学：**
若使用 MHA，每个 Step 需要存储 32 组 K,V。使用 GQA 后只需存储 8 组。显存占用直接降低到原来的 1/4，吞吐量显著提升。

### 3.2 repeat_kv 的高效实现
在计算之前，必须将 KV 的头数扩展到与 Q 一致：

```python
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    
    # 维度技巧：利用 expand 创建视图而不复制内存
    # 增加一个维度 -> expand -> reshape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
```

## 4. Attention 后端调度

Transformers 库通过 `_attn_implementation` 参数来管理不同的计算后端。

### 4.1 Eager 模式
最原始的 PyTorch 算子组合。
- **优点**：逻辑清晰，易于调试。
- **缺点**：$O(N^2)$ 显存复杂度。在序列长度超过 4096 时，显存占用会急剧飙升。

### 4.2 SDPA (PyTorch Native)
```python
attn_output = F.scaled_dot_product_attention(
    query_states, key_states, value_states,
    attn_mask=causal_mask,
    dropout_p=self.attention_dropout if self.training else 0.0,
    is_causal=is_causal,
)
```
- **工作原理**：它是一个分层调度器。
    - 如果硬件是 NVIDIA A100/H100 且满足精度要求，调用 **FlashAttention**。
    - 如果满足内存优化条件，调用 **Memory Efficient Attention** (xformers)。
    - 否则回退到 **C++ Optimized Math** 路径。

### 4.3 FlashAttention-2

![FlashAttention 分块计算与 GPU 内存层次](flash-attention.png "左: GPU 内存层次; 中: FlashAttention tiling; 右: 性能对比")

<!-- IMAGE: 请将上方图片保存为 flash-attention.png。参考来源: FlashAttention 论文 https://ar5iv.labs.arxiv.org/html/2205.14135 -->

由 Tri Dao 提出的革命性算法，目前是高性能训练和推理的唯一选择。

**核心思想：**
1. **Tiling (分块)**：将 $Q, K, V$ 分块加载到 SRAM 中计算。
2. **Online Softmax**：在分块计算过程中增量更新 Softmax 的分母和最大值。
3. **IO 感知**：极大减少了从显存到计算核心的读写次数。

## 5. Mask 与 Cache 管理

### 5.1 4D Causal Attention Mask
在 Transformers 中，Mask 通常被处理为 4D 张量 `[batch_size, 1, query_len, key_len]`。对于因果语言模型，Mask 本质上是一个下三角矩阵，上三角部分填充极小的负数（如 `-1e9`），确保 Softmax 后权重为 0。

```python
def _prepare_4d_causal_attention_mask(attention_mask, input_shape, inputs_embeds, past_key_values_length):
    # 动态创建下三角掩码
    causal_mask = torch.full((input_shape[-1], input_shape[-1]), -1e9, device=inputs_embeds.device)
    causal_mask = torch.triu(causal_mask, diagonal=1)
    
    # 结合外部传入的 padding mask
    if attention_mask is not None:
        attention_mask = attention_mask.to(dtype=inputs_embeds.dtype)
        # 将 padding 位变成极小负数，有效位变成 0
        expanded_mask = (1.0 - attention_mask[:, None, None, :]) * -1e9
        causal_mask = expanded_mask + causal_mask[None, None, :, :]
    return causal_mask
```

### 5.2 KV Cache (Dynamic vs Static)
Qwen3 支持高效的 KV 缓存管理：
- **DynamicCache**: 最常用的缓存。随着生成 token 增加，Tensor 会动态扩张。
- **StaticCache**: 预分配固定长度。配合 `torch.compile` (Inductor) 时表现极佳。

```python
# 推理时的缓存更新逻辑
if past_key_value is not None:
    # 这一步会将当前的 key_states, value_states 拼接到 cache 中
    # 并返回完整的序列缓存
    key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx)
```

## 6. Forward Pass 全流程代码导读

<!-- IMAGE: 用 Excalidraw 画一个横向数据流图: hidden_states → Q/K/V Proj → QK Norm → RoPE → KV Cache Update → repeat_kv → SDPA → O Proj → output。保存为 attn-flow.png -->

让我们串联起以上所有逻辑，看看 Qwen3Attention 的核心 forward 逻辑：

```python
def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None):
    bsz, q_len, _ = hidden_states.size()

    # 1. 投影到 Q, K, V 空间
    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    # 2. Reshape 为 [batch, heads, seq, dim]
    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    # 3. QK Norm (Qwen3 特色，提升大规模训练稳定性)
    query_states = self.q_norm(query_states)
    key_states = self.k_norm(key_states)

    # 4. RoPE 旋转位置编码
    cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

    # 5. KV Cache 管理 (推理加速核心)
    if past_key_value is not None:
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx)

    # 6. GQA 扩展 (如果是 SDPA 或 Eager 模式)
    # FlashAttention 内部通常会处理 GQA 逻辑，无需显式 repeat
    if not use_flash_attention:
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

    # 7. 核心 Attention 计算 (调用底层加速库)
    attn_output = F.scaled_dot_product_attention(
        query_states, key_states, value_states, 
        attn_mask=attention_mask, 
        dropout_p=self.dropout if self.training else 0.0
    )

    # 8. 最后合并多头结果并映射回 hidden_size
    attn_output = attn_output.transpose(1, 2).reshape(bsz, q_len, self.hidden_size)
    attn_output = self.o_proj(attn_output)

    return attn_output
```

## 7. 深度对比与代码调优建议

### 7.1 FlashAttention-2 的底层逻辑
FlashAttention-2 并不是魔法。它之所以快，是因为它大幅减少了 GPU 在显存 (HBM) 和片上缓存 (SRAM) 之间搬运数据的次数。
- **在线 Softmax**: 传统的 Softmax 需要三次读写内存。FlashAttention 采用分块更新法，在一次 Pass 中就能算出结果。
- **分块策略**: Q、K、V 按照显卡 SRAM 大小进行分块。计算核心直接从 SRAM 读取，极大降低了 IO 延迟。

### 7.2 Attention Dropout
在推理阶段，Dropout 应当关闭。但在训练阶段，Dropout 是防止模型过拟合的关键。SDPA 后端会自动处理 `training` 状态，确保推理时 `dropout_p=0.0`。

### 7.3 性能对比总结

| 维度 | Eager | SDPA (Native) | FlashAttention-2 |
| :--- | :--- | :--- | :--- |
| **显存复杂度** | $O(L^2)$ | $O(L)$ | $O(L)$ |
| **IO 开销** | 极高 (多轮读写) | 中 (Fused Kernel) | 极低 (Tile-based) |
| **精度限制** | 无 | FP16/BF16 最佳 | 必须 FP16/BF16 |
| **适用场景** | 调试、代码演示 | 绝大多数推理场景 | 训练、长文本、生产 |

## 8. 硬件部署与配置建议

### 8.1 针对不同硬件的优化方案
- **NVIDIA A100/H100 (Ampere+)**: 
  - **建议**: 全面开启 FlashAttention-2。
  - **效果**: 显存占用线性，推理吞吐量最大化。
- **NVIDIA V100 (Volta)**: 
  - **建议**: 使用 SDPA (Memory Efficient 路径)。
  - **注意**: 不支持 FlashAttention-2，强制开启会报错。
- **消费级显卡 (RTX 30/40系列)**:
  - **建议**: 优先 FlashAttention-2 (支持 BF16)。
  - **配置**: `attn_implementation="flash_attention_2"`。

### 8.2 长文本配置 (32k - 128k)
处理极长文本时，除了硬件加速，还需要注意 `rope_theta` 和 `kv_cache` 的清理策略。建议配合 `PagedAttention` (如 vLLM 架构) 进一步提升显存利用率。

## 9. 结语

Qwen3 的 Attention 实现展示了 LLM 工业界对性能的极致追求。从数学层面的 RoPE 和 GQA，到系统层面的 SDPA 调度，再到硬件层面的 FlashAttention 优化，每一层都在为长序列、高性能推理服务。理解这些底层逻辑，对于我们深入定制模型、优化部署效率具有不可估量的价值。
