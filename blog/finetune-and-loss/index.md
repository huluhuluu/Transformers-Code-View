---
title: "Qwen3 代码阅读: Fine Tune and Loss"
date: 2026-04-03T11:00:00+08:00
lastmod: 2026-04-03T11:00:00+08:00
draft: false
description: "以 Qwen3 为例解读 Transformers 中的微调训练与 Loss 计算"
slug: "transformers-finetune-loss"
tags: ["transformers", "qwen3"]
categories: ["source_code"]
comments: true
math: true
---

# Qwen3 代码阅读: Fine Tune and Loss

在这一篇文章中，我们将深入探讨 Qwen3 模型在 HuggingFace Transformers 框架下的微调逻辑。核心关注点在于 Forward 过程中的 Loss 计算，以及不同微调技术（Full FT, LoRA, QLoRA）的实现细节与内存优化。

## 1. CausalLM 的 Loss 计算

对于因果语言模型（Causal LM），我们的目标是基于当前 Token 预测下一个 Token。在 Transformers 的实现中，这一逻辑被封装在 `Qwen3ForCausalLM` 的 `forward` 方法中。

### 1.1 Forward 中的 Loss

在模型的 `forward` 方法末尾，会根据传入的 `labels` 自动计算 Loss。

```python
# 摘自 Qwen3ForCausalLM.forward() 的简化逻辑
def forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None, # 训练时传入的标签
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    cache_position: Optional[torch.LongTensor] = None,
    logits_to_keep: Union[int, torch.Tensor] = 0, # 控制输出 logits 的范围
    **kwargs,
) -> Union[Tuple, CausalLMOutputWithPast]:

    # 1. 经过 Transformer Decoder Layers 得到各层 hidden_states
    outputs = self.model(
        input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict,
        cache_position=cache_position,
    )

    hidden_states = outputs[0] # 获取最后一层的 hidden_states

    # 2. 只计算需要的 logits，优化内存
    # 这里的 logits_to_keep 是为了减少不必要的 LM Head 计算量
    slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    logits = self.lm_head(hidden_states[:, slice_indices, :])

    loss = None
    if labels is not None:
        # 3. 如果提供了 labels，则调用内置的 loss_function
        # 这里会进行内部的 Shift 逻辑：即预测下一个 Token
        loss = self.loss_function(
            logits=logits, 
            labels=labels, 
            vocab_size=self.config.vocab_size, 
            **kwargs
        )

    return CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )
```

### 1.2 logits_to_keep 优化

`logits_to_keep` 是 Transformers 在 `v4.4x` 之后广泛引入的优化。
- **Training 阶段**：`logits_to_keep` 通常被显式设为整个序列长度（或默认 0 对应全部），因为我们需要对比每个位置的预测。
- **Inference 阶段**：在 Autoregressive Generation 时，我们只需要预测序列中最后一个 Token 之后的概率分布。通过切片 `hidden_states[:, -1:, :]` 再送入 `lm_head`（巨大的 Linear 层），可以节省数 GB 的显存和大量浮点运算。

### 1.3 loss_function 解析

<!-- IMAGE: 截图一个 Label Shift 示意图。画一个两行对齐的序列:
  上行 logits:  [The] [capital] [of] [China] [is]
  下行 labels:  [capital] [of] [China] [is] [Beijing]
  箭头连接 logits[i] → labels[i+1]，说明"每个位置预测下一个 token"
  建议用 Excalidraw 画 -->

Transformers 内部使用的 `loss_function` 实际上是对 `nn.CrossEntropyLoss` 的二次封装。最关键的逻辑是 **Shift (错位)**。

```python
# 模拟 Transformers 内部的 Shift 逻辑
def compute_causal_loss(logits, labels, vocab_size):
    # 假设序列长度为 T
    # logits[i] 预测的是第 i+1 个词
    # 因此我们需要将 logits 的最后一个位置去掉，将 labels 的第一个位置去掉
    
    # logits: [B, T, V] -> [B, T-1, V]
    shift_logits = logits[..., :-1, :].contiguous()
    # labels: [B, T] -> [B, T-1]
    shift_labels = labels[..., 1:].contiguous()
    
    # 将 Batch 和 Seq 维度展平，直接计算交叉熵
    loss_fct = nn.CrossEntropyLoss(ignore_index=-100) # 忽略 Padding 和 Prompt
    loss = loss_fct(shift_logits.view(-1, vocab_size), shift_labels.view(-1))
    
    return loss
```

- **ignore_index=-100**: 这是 PyTorch 交叉熵的默认忽略索引。
- **Masking**: 在指令微调（SFT）中，我们会把 User Prompt 部分的标签设为 `-100`，这样模型只会在回答（Assistant Response）部分更新梯度。

数学上，对于序列 $X = \{x_1, x_2, ..., x_T\}$，Loss $L$ 定义为：
$$L = -\frac{1}{N_{active}}\sum_{t=1}^{T-1} \mathbb{I}(labels_{t+1} \neq -100) \log P(x_{t+1} | x_{\le t})$$

## 2. 微调方式对比

### 2.1 Full Fine-tuning (全参数微调)

全参数微调会加载整个模型并设置为 `requires_grad=True`。
- **资源消耗**：由于需要保存 Adam 优化器状态（每个参数对应 12 字节左右），一个 7B 模型至少需要 80GB+ 显存才能启动。
- **使用场景**：当你有海量特定领域数据，且硬件资源极其充足时。

### 2.2 LoRA Fine-tuning (低秩适配)

![LoRA weight decomposition](lora.png "Left: Full FT updates W directly; Right: LoRA decomposes delta into low-rank A x B")

<!-- IMAGE: Save as lora.png. Source: https://magazine.sebastianraschka.com/p/lora-and-dora-from-scratch -->

LoRA 是目前最主流的参数高效微调（PEFT）方案。

```python
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,           # Rank: 矩阵的秩
    lora_alpha=32,  # Alpha: 缩放因子
    # 在 Qwen3 中，我们通常微调所有的线性投影层
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj", 
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 包装模型
model = get_peft_model(model, lora_config)
# 训练参数仅占总参数量的 0.1% ~ 1%
model.print_trainable_parameters()
```

### 2.3 QLoRA (量化 LoRA)

QLoRA 在 LoRA 基础上加入了 4-bit 量化技术。

- **NF4 (NormalFloat4)**: 针对权重分布设计的量化格式。
- **Double Quantization**: 对量化参数进行再次量化。
- **内存表现**: 让 24GB 的 RTX 3090/4090 能够轻松微调 Qwen3-14B/32B。

## 3. Trainer 训练流程

### 3.1 数据准备与 Tokenization

在处理 SFT 数据时，构造 `input_ids` 和 `labels` 是重中之重。

```python
# 数据构造伪代码
def prepare_sft_data(example):
    prompt = example["instruction"] + example["input"]
    response = example["output"]
    
    # 编码 Prompt 和 Response
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_ids = tokenizer.encode(response, add_special_tokens=False)
    
    # 拼接
    input_ids = prompt_ids + response_ids + [tokenizer.eos_token_id]
    
    # Labels 构造: Prompt 部分设为 -100 (不计算 Loss)
    labels = [-100] * len(prompt_ids) + response_ids + [tokenizer.eos_token_id]
    
    return {"input_ids": input_ids, "labels": labels}
```

### 3.2 TrainingArguments 实践

```python
from transformers import TrainingArguments

args = TrainingArguments(
    output_dir="./qwen3-sft-v1",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8, # 总 Batch Size = 2 * 8 * GPUs
    learning_rate=2e-4,
    weight_decay=0.01,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    bf16=True, # 启用 bfloat16 (Ampere 及以上显卡推荐)
    tf32=True,
    logging_steps=5,
    save_total_limit=3,
    gradient_checkpointing=True # 节省激活值内存
)
```

### 3.3 训练循环核心

每一步训练（Train Step）实际上在做什么？
1.  **Forward**: 数据输入模型，计算输出并根据 `labels` 返回 `loss`。
2.  **Scale Loss**: 如果是多卡训练或梯度累积，对 Loss 进行平滑。
3.  **Backward**: 触发反向传播，计算所有可训练参数的 `grad`。
4.  **Grad Clipping**: 对梯度进行 L2 范数裁剪（通常设为 1.0），防止大模型常见的梯度爆炸问题。
5.  **Optimizer Step**: 根据梯度更新权重。
6.  **Scheduler Step**: 更新学习率（按余弦退火等曲线）。

### 3.4 监控 Loss 与显存 (Monitoring)

<!-- IMAGE: 截图一个典型的训练 Loss 曲线 (wandb / tensorboard)，x 轴 steps，y 轴 loss，展示初始快速下降 → 逐渐收敛的过程。也可以用 matplotlib 模拟画一个。保存为 loss-curve.png -->

在训练过程中，我通常会密切关注以下两个指标：
- **Loss Curve**: 理想情况下，Loss 会在最初的几个 Steps 迅速下降，然后缓慢进入平台期。如果 Loss 长期徘徊在 5.0 以上（对应 Qwen3-7B 的概率分布），通常意味着数据读取或 Tokenization 逻辑出了问题。
- **VRAM Utilization**: 使用 `nvidia-smi` 或 `wandb` 监控。如果显存占用在训练开始后逐渐增加（内存泄漏），通常是由于 `past_key_values` 未被清理或多余的计算图缓存导致的。

## 4. Gradient Checkpointing 机制

![Gradient Checkpointing](gradient-checkpointing.png "Segment network, retain first-layer activations, recompute during backprop")

<!-- IMAGE: Save as gradient-checkpointing.png. Source: https://blog.dailydoseofds.com/p/gradient-checkpointing-save-50-60 -->

Gradient Checkpointing（梯度检查点）是训练大模型不可或缺的技术。

- **原理**：在 Forward 传递时不存储中间层的激活值。当 Backward 传递需要某个激活值时，临时重新跑一遍该层的 Forward。
- **权衡**：
    - **内存**：极大降低（激活值显存占用与层数成正比）。
    - **计算**：增加约 30% 的重计算开销。
    - 对于 Qwen3-7B 这种宽深模型，不开启该功能几乎无法在单卡上训练。

## 5. 实践建议与 Pitfalls

### 5.1 学习率的选择
- **LoRA**: 范围通常在 `1e-4` 到 `5e-4`。如果 Loss 震荡严重，尝试减小 LR 或增加 `warmup_steps`。
- **Full FT**: 范围通常在 `1e-5` 到 `5e-5`。

### 5.2 Batch Size 的陷阱
不要为了追求训练速度而过度减小 Batch Size。过小的有效 Batch Size（如 < 16）会导致模型训练极其不稳定。利用 `gradient_accumulation_steps` 来平衡单次推理显存与收敛稳定性。

### 5.3 Padding Side
- **训练阶段**：习惯上使用 `right padding`，这样模型在处理短句子时更自然。
- **推理阶段**：**必须**使用 `left padding`，否则模型在生成时位置编码（Position IDs）会因为右侧的 Padding 而出现偏移，导致逻辑混乱。

### 5.4 EOS Token 的必要性
在构造数据时，务必在 Response 末尾加上 `<|endoftext|>` 或 `<|im_end|>`。如果没有这个终止符，模型在实际使用中会陷入“话痨”模式，无法主动停止生成。

### 5.5 多机多卡分布式训练
使用 `accelerate launch` 或 `torchrun` 时，确保 `per_device_train_batch_size` 是一致的。对于 Qwen3 这种大模型，建议开启 `fsdp` (Fully Sharded Data Parallel) 或者 `deepspeed_zero3` 来进一步切分布权重。

## 6. 总结与展望

Qwen3 在 Transformers 中的微调核心依然是 Causal Loss 的计算。通过合理利用 LoRA、Gradient Checkpointing 和混合精度训练（BF16），我们可以在有限的硬件资源下，充分发掘这一强大模型的潜力。

在接下来的文章中，我将尝试分析 Qwen3 的 KV Cache 机制与推理加速手段，敬请期待。

---
*本文基于 Transformers v4.49+ 与 PEFT v0.14+ 环境编写。*
