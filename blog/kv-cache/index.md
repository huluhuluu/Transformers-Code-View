---
title: "Qwen3 代码阅读: KV Cache"
date: 2026-04-03T12:00:00+08:00
lastmod: 2026-04-03T12:00:00+08:00
draft: false
description: "以 Qwen3 为例解读 Transformers 中 KV Cache 的实现与优化"
slug: "transformers-kv-cache"
tags: ["transformers", "qwen3"]
categories: ["source_code"]
comments: true
math: true
---

# Qwen3 代码阅读: KV Cache

KV Cache 是 LLM 自回归推理中最关键的优化。在生成式大模型中，由于每个 Token 的生成都依赖于前面所有的 Token，如果每次都从头计算所有位置的 Attention，计算量将随着序列长度呈平方级增长。本文梳理 Transformers 库中 KV Cache 的完整实现，从基本原理到 Qwen3 中的具体代码。

## 1. 为什么需要 KV Cache

### 1.1 自回归生成的冗余计算


<!-- IMAGE: draw a comparison diagram - Left: 'Without KV Cache' recomputing all K,V each step (highlight redundant parts in red); Right: 'With KV Cache' only compute new token K,V and append. Use Excalidraw, save as kv-cache-concept.png -->
在 Transformer 的 Decoder-only 架构中，生成第 $t$ 个 Token 需要对前 $t-1$ 个 Token 进行 Attention 运算。

*   **Without cache**: 为了得到第 $t$ 个 Token 的输出，我们需要计算位置 $0..t-1$ 的 Key 和 Value 矩阵。当生成第 $t+1$ 个 Token 时，我们需要重新计算 $0..t$ 的 K、V。这意味着大量的重复计算，时间复杂度为 $O(t^2)$。
*   **With cache**: 我们将已经计算过的位置 $0..t-1$ 的 Key 和 Value 存储起来（即 KV Cache）。在计算第 $t$ 个 Token 时，我们只计算当前位置的 K、V，然后将其拼接到 Cache 中。这样每生成一个 Token，只需要常数级别的计算量。

### 1.2 Prefill 与 Decode 阶段

![Prefill-Decode architecture](prefill-decode.png)

<!-- IMAGE: Save as prefill-decode.png. Source: https://www.naddod.com/blog/understanding-the-prefill-decode-separation-technique-in-large-model-inference -->

推理过程通常分为两个阶段：

1.  **Prefill phase**: 处理整个 Prompt。一次性计算 Prompt 中所有 Token 的 K、V 并填充到 Cache 中。此阶段计算量大但可以并行化。
2.  **Decode phase**: 逐个生成新 Token。利用前一阶段存下的 Cache，每步只算一个新 Token。此阶段是 Memory-bound（受显存带宽限制）的。

```text
Prefill Phase (Prompt: "The capital of China is"):
Input:  [The, capital, of, China, is]
Output: K[0..4], V[0..4] -> Store in Cache
Next Token Pred: "Beijing"

Decode Phase (Step 1):
Input:  [Beijing] (Position 5)
Cache:  K[0..4], V[0..4]
Compute: K[5], V[5]
Update: Cache = concat(Cache, [K5, V5])
Attention: Q[5] @ K[0..5]
Next Token Pred: "."
```

## 2. Cache 类型 (Transformers 实现)

在最新的 `transformers` 库中，Cache 被抽象为一个基类 `Cache`，并派生出多种实现。这种抽象使得模型代码可以保持统一，而具体的 Cache 策略可以动态切换。

### 2.1 DynamicCache

这是最常用的默认实现。它将每层的 `key_states` 和 `value_states` 存储为 Tensor 列表。

```python
# transformers/cache_utils.py (简化版)
class DynamicCache(Cache):
    def __init__(self) -> None:
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []
        self.seen_tokens = 0  # 记录已经处理了多少个 token

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # 如果是该层第一次存入 cache
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            # 否则进行拼接 (batch, num_heads, seq_len, head_dim)
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
        
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2]
```

### 2.2 StaticCache

`StaticCache` 会根据预设的最大长度（`max_cache_len`）预先分配固定大小的显存。

```python
# StaticCache 示例逻辑
class StaticCache(Cache):
    def __init__(self, config, max_batch_size, max_cache_len, device, dtype):
        # 预先分配全零 Tensor
        self.key_cache = torch.zeros(
            config.num_hidden_layers, max_batch_size, config.num_key_value_heads, 
            max_cache_len, config.head_dim, device=device, dtype=dtype
        )
        self.value_cache = torch.zeros(...)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # 使用索引填充而非 torch.cat，避免动态形状
        k_out = self.key_cache[layer_idx]
        v_out = self.value_cache[layer_idx]
        
        bsz, heads, seq_len, dim = key_states.shape
        seen_tokens = cache_kwargs["cache_position"]
        
        k_out[:, :, seen_tokens : seen_tokens + seq_len, :] = key_states
        v_out[:, :, seen_tokens : seen_tokens + seq_len, :] = value_states
        return k_out, v_out
```
这在配合 `torch.compile()` 使用时非常有用，因为它可以避免动态 Tensor 形状导致的 CUDA Graph 重新录制。

### 2.3 SlidingWindowCache

针对具有滑动窗口注意力（Sliding Window Attention）的模型（如 Mistral 或某些 Qwen 变体）。它只保留最近 $W$ 个 Token 的 Cache，超出窗口的旧 K、V 会被丢弃，从而保持显存占用恒定。

## 3. Qwen3 中的 KV Cache 流程

Qwen3 延续了 Qwen 系列的高效设计，在 `Qwen3Attention` 类中处理 Cache 的逻辑清晰易懂。

### 3.1 Attention 中的 Cache 更新

以下是 `Qwen3Attention.forward` 中的核心代码片段。注意在 Qwen3 中，KV Cache 的更新发生在 RoPE 之后。

```python
def forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    bsz, q_len, _ = hidden_states.size()

    # 1. 计算 Q, K, V
    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    # 2. Reshape & Transpose: (bsz, num_heads, q_len, head_dim)
    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    # 3. 应用旋转位置编码 (RoPE)
    cos, sin = self.rotary_emb(value_states, position_ids)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    # 4. 更新 KV Cache
    if past_key_value is not None:
        # cache_kwargs 可以包含 cache_position 等信息用于 StaticCache
        cache_kwargs = {"cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

    # 5. GQA: 扩展 KV 头
    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)

    # 6. 计算 Scaled Dot-Product Attention
    # 使用 Flash Attention 2 或 SDPA
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=attention_mask,
        dropout_p=self.attention_dropout if self.training else 0.0,
        is_causal=True if attention_mask is None and q_len > 1 else False,
    )

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.view(bsz, q_len, self.hidden_size)
    attn_output = self.o_proj(attn_output)

    return attn_output, None, past_key_value
```

### 3.2 GQA 与 KV Cache

Qwen3 采用了分组查询注意力（Grouped Query Attention, GQA）。这意味着 `num_key_value_heads`（KV 头数）小于 `num_attention_heads`（Q 头数）。

*   **节省显存**: KV Cache 存储的头数变少，直接降低了显存占用。
*   **计算对齐**: 在进行 Attention 计算前，需要通过 `repeat_kv` 函数将 KV 头“广播”到和 Q 头一样多。

```python
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    将 KV 头从 num_kv_heads 扩展到 num_heads
    (batch, num_kv_heads, seq_len, head_dim) -> (batch, num_heads, seq_len, head_dim)
    """
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    
    # 巧妙利用 expand 机制，在原有内存基础上进行视图扩展，避免实际的数据拷贝
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)
```

### 3.3 Cache 大小计算


<!-- IMAGE: draw a bar chart comparing KV Cache VRAM usage at different sequence lengths (1K / 4K / 16K / 32K) for Qwen3-8B. Use matplotlib. -->
KV Cache 是推理显存占用的“大头”。以 Qwen3-8B 为例（假设 32 层, 8 个 KV 头, head_dim=128, 使用 FP16）：

1.  **单层单 Token 占用**: 
    $2 \text{ (K and V)} \times 8 \text{ (heads)} \times 128 \text{ (head\_dim)} \times 2 \text{ (FP16 bytes)} = 4096 \text{ Bytes} = 4 \text{ KB}$
2.  **全模型单 Token 占用**:
    $32 \text{ (layers)} \times 4 \text{ KB} = 128 \text{ KB}$
3.  **4096 长度时的 Cache 占用**:
    $4096 \times 128 \text{ KB} = 524,288 \text{ KB} = 512 \text{ MB}$

这意味着对于 Batch Size 为 1 的 4K 长度生成，仅 KV Cache 就要吃掉 0.5 GB。如果是 Batch Size 32，那就是 16 GB！这解释了为什么在高并发场景下，KV Cache 优化是重中之重。

## 4. use_cache 参数流转

<!-- IMAGE: 截图一个纵向流程图 (sequence diagram 风格)，展示 use_cache 的流转:
  User → model.generate(use_cache=True)
    → Qwen3ForCausalLM.forward()
      → Qwen3Model.forward() → 创建 DynamicCache
        → Layer 0: Attention.forward() → cache.update()
        → Layer 1: ...
        → Layer N: ...
      → 返回 past_key_values
    → 采样 next token
    → 再次调用 forward(input_ids=[new_token], past_key_values=cache)
-->

在 Transformers 中，Cache 的生命周期管理非常精妙，主要通过 `generate` 方法和模型的 `forward` 方法协作完成：

1.  **Entry Point**: 用户调用 `model.generate(input_ids, use_cache=True)`。
2.  **Model Forward (Initial)**: 
    *   `generate` 第一次调用模型 `forward`。
    *   `Qwen3Model.forward` 发现 `past_key_values` 为 `None`，于是创建一个空的 `DynamicCache`。
    *   模型遍历每一层，Attention 填充 Cache。
    *   返回第一个 Token 的 Logits 和填充好的 `past_key_values`。
3.  **Generation Loop**:
    *   `generate` 从 Logits 中采样出新 Token。
    *   将新 Token 和 **上一步返回的 Cache** 再次传给模型 `forward`。
    *   **重要**: 此时 `input_ids` 长度仅为 1。
4.  **Attention Update**: 
    *   Attention 模块看到 `past_key_values` 不为空。
    *   只计算当前这 1 个 Token 的 Q, K, V。
    *   调用 `past_key_value.update()`，将新的 1 个 KV 拼接到历史记录中。
5.  **Output**: 返回新 Token 的结果和不断增长的 Cache。

## 5. Cache 优化方向

随着模型序列长度的增加（如 128K 甚至 1M），KV Cache 成为了瓶颈。目前业界有几个主要的优化方向：

### 5.1 Quantized KV Cache (INT8/INT4)
将 Cache 以 INT8 甚至 INT4 格式存储。虽然计算时需要反量化回到 FP16/BF16，但能极大缓解显存压力，允许更大的 Batch Size。
Transformers 目前已支持 `Quanto` 或 `BitsAndBytes` 对 Cache 进行量化。

### 5.2 PagedAttention (vLLM 核心)

![KV Cache memory fragmentation](paged-attention.png)

<!-- IMAGE: Save as paged-attention.png. Source: https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/ -->
借鉴操作系统的分页内存管理。传统的 KV Cache 要求显存是连续的，这会导致严重的碎片化。PagedAttention 将 Cache 划分为固定大小的“块”，按需分配，极大提高了显存利用率和并发能力。

### 5.3 Token Eviction (H2O, StreamingLLM)
并不是所有历史 Token 都对当前生成同等重要。
*   **StreamingLLM**: 发现 Attention 总是高度关注前几个 Token（Attention Sink）和最近的 Token。
*   **H2O (Heavy Hitter Oracle)**: 动态保留那些被关注最多的 Token。

| 优化技术 | 主要解决的问题 | 核心思想 |
| :--- | :--- | :--- |
| **GQA** | 显存占用与带宽 | 共享 KV 头 |
| **PagedAttention** | 显存碎片 | 非连续内存管理 |
| **Quantization** | 显存容量 | 降低数据位宽 |
| **StreamingLLM** | 无限长度推理 | 固定窗口 + Attention Sink |

---
**Summary**: KV Cache 是 LLM 能够“流畅”输出的基础。通过阅读 Qwen3 的源码，我们可以看到 `transformers` 库正朝着更加模块化（Cache 类抽象）和高效化（GQA、RoPE 整合）的方向演进。对于开发者来说，理解其内部流转逻辑是进行推理加速优化的第一步。
