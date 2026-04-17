---
title: "Qwen3 代码阅读: Module Construction"
date: 2026-04-03T10:00:00+08:00
lastmod: 2026-04-03T10:00:00+08:00
draft: false
description: "以 Qwen3 为例解读 HuggingFace Transformers 的模型构建流程"
slug: "transformers-module-construction"
tags: ["transformers", "qwen3"]
categories: ["source_code"]
comments: true
math: true
---

# Qwen3 代码阅读: Module Construction

本文以 Qwen3 模型代码为例，梳理 HuggingFace Transformers 库中一个 CausalLM 模型从 config 到完整模型的构建流程。代码基于 `transformers/models/qwen3/modeling_qwen3.py`。

## 1. 整体结构

<!-- IMAGE: 用 draw.io / Excalidraw 画一个纵向架构图:  Input Tokens → Embedding → N × DecoderLayer(Attn + MLP) → RMSNorm → LM Head → Output Logits。保存为 architecture.png -->

在阅读代码之前，我们先通过一个树状图看清 Qwen3ForCausalLM 的组件层次。这是典型的 Decoder-only 架构：

```
Qwen3ForCausalLM
  ├── self.model = Qwen3Model(config)
  │     ├── self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
  │     ├── self.layers = nn.ModuleList([Qwen3DecoderLayer(config, layer_idx) for ...])
  │     │     └── Qwen3DecoderLayer
  │     │           ├── self.self_attn = Qwen3Attention(config, layer_idx)
  │     │           ├── self.mlp = Qwen3MLP(config)
  │     │           ├── self.input_layernorm = Qwen3RMSNorm(config.hidden_size)
  │     │           └── self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size)
  │     └── self.norm = Qwen3RMSNorm(config.hidden_size)
  └── self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
```

## 2. Qwen3Config

一切的起点是 `Qwen3Config`。在 `configuration_qwen3.py` 中定义了模型的所有超参数。

```python
class Qwen3Config(PretrainedConfig):
    model_type = "qwen3"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=151936,         # 词表大小
        hidden_size=4096,          # 隐藏层维度
        num_hidden_layers=32,      # 循环层数 (Decoder Layers)
        num_attention_heads=32,    # Query Head 数量
        num_key_value_heads=8,     # Key/Value Head 数量 (用于 GQA)
        intermediate_size=11008,   # MLP 内部维度
        max_position_embeddings=32768, # 最大序列长度
        rope_theta=10000.0,        # RoPE 的底数
        head_dim=128,              # 每个 head 的维度
        # ...
    ):
        super().__init__(...)
```

这里值得注意的一点是 `num_key_value_heads < num_attention_heads`。这意味着 Qwen3 使用了 **Grouped Query Attention (GQA)**。Query heads 被分成了几组，每组共享一对 KV head，这在保持推理性能的同时大幅减少了 KV Cache 的显存占用。

## 3. Qwen3Model

`Qwen3Model` 是去掉 head 后的主体部分，它管理所有的 `Qwen3DecoderLayer`。

### 3.1 __init__

在初始化阶段，模型会根据 `config` 实例化各个组件：

```python
# modeling_qwen3.py
class Qwen3Model(Qwen3PreTrainedModel):
    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        # 1. Token Embedding 层
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        
        # 2. Decoder 层列表 (ModuleList)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        
        # 3. 最终的 RMSNorm (Final Norm)
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        # 权重初始化
        self.post_init()
```

### 3.2 forward

`forward` 方法定义了数据流经模型的顺序：

```python
def forward(self, input_ids, attention_mask, position_ids, past_key_values, ...):
    # 1. 查找 Embedding
    inputs_embeds = self.embed_tokens(input_ids)
    
    hidden_states = inputs_embeds

    # 2. 逐层通过 Decoder Layers
    for decoder_layer in self.layers:
        # 将上一层的输出作为下一层的输入
        layer_outputs = decoder_layer(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_values,
        )
        hidden_states = layer_outputs[0]

    # 3. 最后的层归一化
    hidden_states = self.norm(hidden_states)
    
    # 返回 BaseModelOutputWithPast 封装的结果
    return BaseModelOutputWithPast(last_hidden_state=hidden_states, ...)
```

## 4. Qwen3DecoderLayer

`Qwen3DecoderLayer` 是模型的最小重复单元，包含 Attention 和 MLP 两个核心子模块。

### 4.1 Pre-Norm 架构

![Post-LN vs Pre-LN](pre-post-ln.png "图: (a) Post-LN (b) Pre-LN，Qwen3 采用右侧 Pre-LN 结构")

<!-- IMAGE: 请将上方图片保存为 pre-post-ln.png。参考来源: https://zenn.dev/yuto_mo/articles/973100039dc49d -->

Qwen3 采用了标准的 **Pre-Norm** 结构，即 LayerNorm (RMSNorm) 发生在子模块计算之前，并且带有残差连接。

```python
# 伪代码逻辑
# 1. Attention 分支
residual = hidden_states
hidden_states = self.input_layernorm(hidden_states) # 先归一化
hidden_states, self_attn_weights, present_key_value = self.self_attn(...)
hidden_states = residual + hidden_states            # 再残差连接

# 2. MLP 分支
residual = hidden_states
hidden_states = self.post_attention_layernorm(hidden_states) # 先归一化
hidden_states = self.mlp(hidden_states)
hidden_states = residual + hidden_states                    # 再残差连接
```

### 4.2 Qwen3MLP

MLP 模块采用了 **SwiGLU** 激活函数结构。

![SwiGLU 门控机制示意图](swiglu.png "SwiGLU: 输入分为两路，一路经 sigmoid 门控后与另一路逐元素相乘")

<!-- IMAGE: 请将上方图片保存为 swiglu.png 放到本文同目录下。参考来源: https://azizbelaweid.substack.com/p/what-is-swiglu-how-to-implement-it -->

```python
class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        
        # 门控投影层
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        # 上投影层
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        # 下投影层
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act] # 通常是 "silu"

    def forward(self, x):
        # SwiGLU: down_proj(act(gate_proj(x)) * up_proj(x))
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

SwiGLU 的核心在于它使用了一个门控机制：`gate_proj(x)` 经过 SiLU 激活后，与 `up_proj(x)` 的线性输出点积，最后再投影回原来的维度。

## 5. Qwen3RMSNorm

Qwen3 使用了 **RMSNorm (Root Mean Square Layer Normalization)** 代替标准的 LayerNorm。

其数学公式为：
$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + \epsilon}} \cdot \gamma$$

代码实现如下：

```python
class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        # 唯一的学习参数 weight (gamma)
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        # 计算均方根
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # 归一化并乘上权重
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)
```

相比 LayerNorm，RMSNorm 不需要计算均值（Mean-centering），因此在计算上更高效。

## 6. Weight Tying

在 `Qwen3ForCausalLM` 中，通常会看到词表 Embedding 和最后的线性输出层共享权重：

```python
# Qwen3ForCausalLM 的定义中
_tied_weights_keys = ["lm_head.weight"]
```

这意味着 `lm_head.weight` 指向的是 `embed_tokens.weight` 的同一块显存。
- **优点**：大幅减少模型参数量（尤其是在 Qwen 这种 15w+ 词表的大模型中，能省下几亿参数）。
- **逻辑**：Embedding 是将 ID 映射到语义空间，LM Head 是将语义空间映射回 ID，两者逻辑上是对称的。

<!-- IMAGE: 截图 print(model) 的终端输出，展示 Qwen3ForCausalLM 的模块树。命令: python -c "from transformers import AutoModelForCausalLM; m = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B'); print(m)" -->

## 7. 初始化与加载

所有的 Qwen3 组件都继承自 `Qwen3PreTrainedModel`，它管理着权重的加载逻辑。

```python
# 使用示例
from transformers import Qwen3ForCausalLM, Qwen3Config

# 1. 加载配置
config = Qwen3Config.from_pretrained("path/to/qwen3-7b")

# 2. 实例化模型 (此时调用的是各个组件的 __init__)
model = Qwen3ForCausalLM(config)

# 3. 加载权重
# from_pretrained 内部会调用 model.load_state_dict()
# 并触发 post_init() 进行最后的权重初始化处理
```

`post_init()` 会对模型的权重进行特殊的初始化（如对 `gate_proj` 使用不同的标准差），并根据配置处理词向量权重共享。

至此，Qwen3 的基本模块构建流程已梳理完毕。每一层都是解耦的，这使得 Transformers 库能够轻松支持各种混合架构和分布式策略。
