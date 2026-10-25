---
title: "DeepSeek V4 模型结构：代码与技术报告对照"
date: 2026-10-25T12:00:00+08:00
lastmod: 2026-10-25T12:00:00+08:00
draft: false
description: "对照官方参考实现与技术报告，梳理 V4 Flash / Pro 的 mHC、CSA / HCA、共享 KV、MoE、MTP、张量维度与缓存路径"
slug: "deepseek-v4-architecture-code-report"
tags: ["deepseek", "llm", "模型结构", "source_code", "attention", "moe"]
categories: ["source_code"]
comments: true
math: true
---

# DeepSeek V4 模型结构：代码与技术报告对照

- [DeepSeek V4 模型结构：代码与技术报告对照](#deepseek-v4-模型结构代码与技术报告对照)
  - [1. 资料与代码入口](#1-资料与代码入口)
  - [2. Flash 与 Pro 的配置](#2-flash-与-pro-的配置)
  - [3. 整体前向与层分配](#3-整体前向与层分配)
  - [4. mHC：4 路残差如何进出分支](#4-mhc4-路残差如何进出分支)
    - [4.1 计算混合系数](#41-计算混合系数)
    - [4.2 汇聚与回写](#42-汇聚与回写)
  - [5. Query、共享 KV 与输出投影](#5-query共享-kv-与输出投影)
    - [5.1 Query 低秩投影](#51-query-低秩投影)
    - [5.2 K 与 V 使用同一个向量](#52-k-与-v-使用同一个向量)
    - [5.3 部分 RoPE 与逆旋转](#53-部分-rope-与逆旋转)
    - [5.4 分组低秩输出](#54-分组低秩输出)
  - [6. CSA 与 HCA 如何压缩序列](#6-csa-与-hca-如何压缩序列)
    - [6.1 CSA：步长 4，覆盖前后两个分组](#61-csa步长-4覆盖前后两个分组)
    - [6.2 HCA：每 128 个 token 压成一条](#62-hca每-128-个-token-压成一条)
    - [6.3 因果可见性](#63-因果可见性)
  - [7. Indexer 与核心 Attention](#7-indexer-与核心-attention)
    - [7.1 Indexer 使用另一套压缩状态](#71-indexer-使用另一套压缩状态)
    - [7.2 一个 softmax 同时处理 SWA 与全局条目](#72-一个-softmax-同时处理-swa-与全局条目)
  - [8. MoE：哈希路由与内容路由](#8-moe哈希路由与内容路由)
    - [8.1 前三层查表，后续层按内容选择](#81-前三层查表后续层按内容选择)
    - [8.2 专家 FFN 与截断](#82-专家-ffn-与截断)
  - [9. LM Head 与 MTP](#9-lm-head-与-mtp)
    - [9.1 主干输出](#91-主干输出)
    - [9.2 MTP 是额外模块](#92-mtp-是额外模块)
  - [10. Prefill、Decode 与缓存大小](#10-prefilldecode-与缓存大小)
    - [10.1 缓存内容](#101-缓存内容)
    - [10.2 逻辑字节与部署字节分开计算](#102-逻辑字节与部署字节分开计算)
    - [10.3 报告与参考代码的边界](#103-报告与参考代码的边界)
  - [11. 维度与因果边界检查](#11-维度与因果边界检查)
  - [参考资料](#参考资料)

沿 token ID → Embedding → mHC Block → Attention / MoE → LM Head 阅读官方参考实现，同时对照技术报告中的定义。以 Flash 展开具体维度，Pro 的差异单独列出。笔试版见 [DeepSeek V4 Flash 模型结构与维度](https://github.com/huluhuluu/coding-interview-notes/blob/main/blog/deepseek-v4-flash-architecture/index.md)，后续结构变化见 [DeepSeek V4.1 Flash](../deepseek-v41-architecture/index.md)。

## 1. 资料与代码入口

技术报告为 [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/html/2606.19348v1)。本文固定下列模型 revision，核对日期为 2026-10-25；不使用 `main` 的浮动行号。

| 模型 | revision | 配置 |
|------|------|------|
| V4 Flash | `60d8d70770c6776ff598c94bb586a859a38244f1` | [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json) |
| V4 Pro | `b5968e9190ef611bbf34a7229255be88a0e937c1` | [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/config.json) |

两者使用相同的参考 `model.py`，尺寸从各自 [inference/config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/config.json) 传入。`ModelArgs` 的默认值是演示配置，不能据此推断发布模型大小。

| 阅读内容 | 技术报告 | Flash 参考代码 |
|------|------|------|
| 总体前向与输出 | §2、§4.2.1 | [Transformer、ParallelHead](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L703) |
| mHC 残差流 | §2.2 | [Block.hc_pre / hc_post](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L647) |
| CSA / HCA 压缩 | §2.3.1、§2.3.2 | [Compressor](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L279) |
| 稀疏索引 | §2.3.1 | [Indexer](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L380) |
| 共享 KV、RoPE、输出投影 | §2.3 | [Attention](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L436) |
| 路由与专家 | §2.1、§4.2.3 | [Gate、Expert、MoE](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L546) |
| MTP | §2.1 | [MTPBlock](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L738) |
| 量化、稀疏 Attention、Sinkhorn | §2.2、§2.3.3、§3 | [kernel.py](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/kernel.py) |

下文使用**未按 TP / EP 切分的逻辑维度**。`B` 为 batch，`S` 为本次输入长度，`L=start_pos+S` 为总有效长度，`T=B×S`。权重按 PyTorch 的 `[out,in]` 表示；量化打包形状另算。

## 2. Flash 与 Pro 的配置

| 字段 / 符号 | Flash | Pro |
|------|------|------|
| `hidden_size`，D | 4096 | 7168 |
| `num_hidden_layers`，N | 43 | 61 |
| `vocab_size`，V | 129280 | 129280 |
| `hc_mult`，M | 4 | 4 |
| `num_attention_heads`，H | 64 | 128 |
| `head_dim`，d | 512 | 512 |
| `qk_rope_head_dim` | 64 | 64 |
| `q_lora_rank`，Rq | 1024 | 1536 |
| `o_groups`，G | 8 | 16 |
| `o_lora_rank`，Ro | 1024 | 1024 |
| `sliding_window`，W | 128 | 128 |
| `index_n_heads` / `index_head_dim` | 64 / 128 | 64 / 128 |
| `index_topk`，K | 512 | 1024 |
| 路由专家 / 共享专家 | 256 / 1 | 384 / 1 |
| 每 token 激活路由专家 | 6 | 6 |
| `moe_intermediate_size`，F | 2048 | 3072 |
| `num_hash_layers` | 3 | 3 |
| `routed_scaling_factor` | 1.5 | 2.5 |
| MTP 层数 | 1 | 1 |
| 最大上下文配置 | 1048576 | 1048576 |

`head_dim` 不能由 `D/H` 推导。Flash 的 `D/H=64`，实际 d 为 512，Q 投影后宽度是 `64×512=32768`。4 路 mHC 流与 Attention head 是两根不同的轴。

报告中的 Flash 284B / 13B、Pro 1.6T / 49B 分别表示总参数与每 token 激活参数的约数。激活参数不等于权重驻留量，也不能直接换算为实际 FLOPs；Attention 还受历史长度和可见条目数影响。

## 3. 整体前向与层分配

![V4 Flash 的整体结构和单个 Block 的张量维度](images/v4-overview.png "图 1：依据官方 Transformer / Block 前向整理，维度为 Flash 的逻辑维度。")

Embedding 权重 `[129280,4096]` 将 `[B,S]` 映射为 `[B,S,4096]`，随后沿新轴复制 4 次：

```python
# 摘写 Transformer.forward；这里只展示数据流。
h = embed(input_ids)                     # [B,S,D]
h = h.unsqueeze(2).repeat(1, 1, 4, 1)    # [B,S,4,D]
for layer in layers:
    h = layer(h, start_pos, input_ids)    # Attention 与 MoE 各回写一次残差流
logits = head(h, hc_fn, hc_scale, hc_base, norm) # 默认仅最后位置：[B,V]
```

初始的 4 路内容相同，之后由不同混合系数逐步分化。每个 Attention / MoE 分支仍只处理 D 维向量。

层号从 **0** 开始，读取 `compress_ratios[:num_hidden_layers]`：

| 模型 | 仅 SWA | CSA，r=4 | HCA，r=128 |
|------|------|------|------|
| Flash | 0、1，共 2 层 | 2、4、…、42，共 21 层 | 3、5、…、41，共 20 层 |
| Pro | 无 | 2、4、…、60，共 30 层 | 0、1 及 3、5、…、59，共 31 层 |

**Pro 的前两层是 HCA，不能套用 Flash 的前两层 SWA。** 两个数组末尾均另有一个 0，供 MTP 使用；不计入 43 / 61 层主干。

## 4. mHC：4 路残差如何进出分支

### 4.1 计算混合系数

对一个子层，输入 `X[B,S,4,D]` 展平为 `[B,S,4D]`，投影到 `2M+M²=24` 个数。Flash 的混合权重为 `[24,16384]`，Pro 为 `[24,28672]`。

`hc_pre` 的投影先乘以输入 RMS 的倒数，再使用可学习 scale / base，分成三组：

| 系数 | 形状 | 约束与用途 |
|------|------|------|
| pre | `[B,S,4]` | `sigmoid+eps`，汇聚分支输入 |
| post | `[B,S,4]` | `2×sigmoid`，把分支输出分配回各流 |
| comb | `[B,S,4,4]` | Sinkhorn 行列交替归一化，混合旧残差 |

配置为 20 次 Sinkhorn 迭代；comb 近似双随机，行和、列和接近 1。pre / post 不是 softmax 概率，不要求各自总和为 1。

### 4.2 汇聚与回写

令 `F` 表示 RMSNorm 后的 Attention 或 MoE：

$$
z_{b,t,:}=\sum_i \mathrm{pre}_{b,t,i}X_{b,t,i,:},
$$

$$
Y_{b,t,j,:}=\mathrm{post}_{b,t,j}F(z)_{b,t,:}
+\sum_i\mathrm{comb}_{b,t,i,j}X_{b,t,i,:}.
$$

`i` 是旧流，`j` 是新流，与 `hc_post` 中的归约方向一致。Attention 和 MoE 分别拥有一套参数，整体为：

```text
[B,S,4,D] → hc_pre → RMSNorm → Attention → hc_post → [B,S,4,D]
          → hc_pre → RMSNorm → MoE       → hc_post → [B,S,4,D]
```

这里的残差不是 `X+F(X)`，也不是把 4D 宽度直接送进 Attention。V4 每个子层使用**当前残差产生的 pre**；V4.1 的 Single-Pass mHC 会改变这条依赖。

## 5. Query、共享 KV 与输出投影

### 5.1 Query 低秩投影

| 步骤 | Flash 输出 | Pro 输出 |
|------|------|------|
| 分支输入 | `[B,S,4096]` | `[B,S,7168]` |
| `wq_a` + `q_norm` | `[B,S,1024]` | `[B,S,1536]` |
| `wq_b` + 拆 head | `[B,S,64,512]` | `[B,S,128,512]` |
| 每个 head 的无仿射 RMS 归一化 | 同上 | 同上 |
| 最后 64 维 RoPE | 同上 | 同上 |

以 Flash 为例，`wq_a.weight[1024,4096]`、`wq_b.weight[32768,1024]`。中间向量 `qr` 也交给 Indexer；这里的 `q_lora_rank` 是模型内的分解投影宽度，不是额外的微调 adapter。

### 5.2 K 与 V 使用同一个向量

局部分支先经 `wkv[D→512]` 和 RMSNorm，得到 `[B,S,512]`，然后对最后 64 维施加 RoPE。核心 kernel 用同一个向量做 key 点积和 value 加权求和：

$$K_t=V_t=c_t\in\mathbb{R}^{512}.$$

因此缓存不是两份 512 维向量，也不是每个 Q head 各存一份。512 已包含 `448+64`，无需再拼接一份 RoPE key。

全局 Compressor 直接从分支输入 X 投影生成独立的压缩 KV，**不是对这里已经生成的 SWA KV 做平均池化**。

### 5.3 部分 RoPE 与逆旋转

Q、KV 都只旋转最后 64 维。共享向量同时作为 V，会把旋转带进加权输出，所以代码在 Attention 输出的最后 64 维再施加 Query 位置的逆旋转：

$$
R(-t)\sum_j a_{t,j}R(p_j)v_j
=\sum_j a_{t,j}R(p_j-t)v_j.
$$

这让该部分输出保留相对位置关系。普通 decoder 常见的“只旋转 Q/K，不处理 Attention 输出”不能原样照搬。

压缩向量 j 的 RoPE 位置取 `j×r`，即其分组起点。纯 SWA 层使用 `rope_theta=10000` 并关闭 YaRN；有压缩分支的层使用 `compress_rope_theta=160000`，配合原始 65536 长度和 factor=16 的 YaRN 配置。

### 5.4 分组低秩输出

Flash 的 Attention 输出 `[B,S,64,512]` 先按 G=8 分组，每组 8 个 head：

```text
[B,S,64,512]
  → [B,S,8,4096]
  → 各组独立投影 4096→1024
  → [B,S,8,1024]
  → flatten：[B,S,8192]
  → wo_b：[4096,8192]
  → [B,S,4096]
```

代码中 `wo_a.weight` 的存储逻辑形状为 `[8192,4096]`，解释成 `[8,1024,4096]`，用 `einsum("bsgd,grd->bsgr", ...)`。它是分组线性映射，不是把 32768 维整体送入一个普通的 8192 输出 Linear。

按矩阵参数量计算，Flash 的普通 O 投影需 `32768×4096=134217728` 个参数；分组分解需 `8×4096×1024+8192×4096=67108864`。这是参数与乘加规模的比较，不代表端到端延迟恰好减半。

Pro 仍是每组 8 个 head，但共有 16 组，拼接宽度变为 16384，最后映射到 7168。

## 6. CSA 与 HCA 如何压缩序列

![V4 的 CSA 重叠压缩和 HCA 非重叠压缩](images/v4-compression.png "图 2：展示不同全局分支的压缩范围；SWA 原始 KV 另行保留。")

### 6.1 CSA：步长 4，覆盖前后两个分组

CSA 的 `wkv` / `wgate` 均把 D 映射到 `2×512=1024`。每 4 个 token 分为一组，投影向量的两半分别服务于相邻的压缩输出。

对分组 j：当前组的后半 512 维，与前一组的前半 512 维拼成 `[8,512]`；gate 加上学习到的 `ape[4,1024]` 后做同样变换。每个通道独立沿 8 个位置做 softmax，再加权求和：

$$
c_{j,k}=\sum_{u\in\mathcal{U}_j}
\frac{\exp(g_{u,k}+b_{u,k})}{\sum_{v\in\mathcal{U}_j}\exp(g_{v,k}+b_{v,k})}v_{u,k}.
$$

`k` 是特征通道，不是 Attention head。首组缺少前一组，其 gate 填 `-inf`、value 填 0。相邻输出覆盖范围重叠，但每 4 个 token 只新增一条 KV，最终长度为 `floor(L/4)`，不是 `L/8`。

### 6.2 HCA：每 128 个 token 压成一条

HCA 的投影宽度为 512，`ape[128,512]`，无重叠。池化沿 `[128,512]` 的 128 轴进行，每个通道有自己的 gate 分布。

| 项目 | CSA | HCA |
|------|------|------|
| r | 4 | 128 |
| KV / gate 投影输出 | `[B,S,1024]` | `[B,S,512]` |
| 单条输出的池化范围 | `[8,512]`，首条有填充 | `[128,512]` |
| 完成后的 KV 数 | `floor(L/4)` | `floor(L/128)` |
| Indexer | 有 | 无 |
| 全局 Attention 可见范围 | 选中的 K 条 | 全部已完成条目 |

两种分支完成池化后都做 RMSNorm、部分 RoPE。Decode 的未完成分组留在 `kv_state/score_state`；只有 `(start_pos+1)%r==0` 时新增压缩向量。

### 6.3 因果可见性

对从 0 开始的位置 t，允许读取的压缩条目数为 `floor((t+1)/r)`，即只有已经完成的分组可见。未完成分组中的近邻信息由 SWA 覆盖。

例如 r=4：t=2 尚无压缩条目，t=3 首条完成，t=7 第二条完成。虽然一条 CSA 向量可能覆盖前后 8 个位置，仍不能在当前 4-token 分组完成前暴露给 Query。

## 7. Indexer 与核心 Attention

### 7.1 Indexer 使用另一套压缩状态

V4 的 Indexer 有自己的 128 维 Compressor。其输入仍来自 X，而不是把主 KV 的 512 维投影成 128 维；这一点在 V4.1 会改变。

| 张量 | Flash 逻辑形状 |
|------|------|
| 主 Query 中间向量 `qr` | `[B,S,1024]` |
| Indexer Q | `[B,S,64,128]` |
| 独立压缩的 Indexer K | `[B,floor(L/4),128]` |
| head 权重 | `[B,S,64]` |
| 聚合后的索引分数 | `[B,S,floor(L/4)]` |
| Top-K 索引 | `[B,S,min(512,floor(L/4))]` |

索引分数为各 head 的 `ReLU(q·k)` 乘学习到的权重后求和。代码中的权重还含 `128^-0.5×64^-0.5` 的缩放；不应把它当成主 Attention 的 softmax 概率。

Q/K 经过 Hadamard 旋转并模拟 FP4 量化。因果 mask 先把未完成压缩条目的分数设为 `-inf`，Top-K 后把无效选择改为 -1，避免短前缀错误读取未来或填充值。

### 7.2 一个 softmax 同时处理 SWA 与全局条目

选中的全局条目与最多 128 条 SWA KV 拼在一起，再执行一次核心 Attention；不是两次独立 softmax 后相加。

对 head h，令 `J_t` 为有效的 SWA 和全局位置集合：

$$
o_{t,h}=\sum_{j\in J_t}
\frac{\exp(q_{t,h}^{\mathsf T}c_j/\sqrt{512})}
{\exp(s_h)+\sum_{u\in J_t}\exp(q_{t,h}^{\mathsf T}c_u/\sqrt{512})}c_j.
$$

`s_h` 是可学习的 sink logit，只加到分母，没有额外的 value 向量。因此实际 KV 的权重和可以小于 1。

Flash 的 CSA 每个 Query 最多读取 `128+512=640` 条；Pro 为 1152 条。HCA 不做 Top-K，在 L=1048576 时有 8192 条全局 KV。CSA 的核心 Attention 读取数有上限，但 Indexer 仍随 `L/4` 扫描，不能据此说整个 Attention 对上下文长度是 O(1)。

## 8. MoE：哈希路由与内容路由

### 8.1 前三层查表，后续层按内容选择

先把 `[B,S,D]` 展平为 `[T,D]`。Flash 路由矩阵 `[256,4096]` 产生 `[T,256]` 分数，经过 `sqrt(softplus(logits))`。

| 主干层号 | 专家 ID 来源 | 专家权重来源 |
|------|------|------|
| 0、1、2 | `tid2eid[token_id]`，表形状 `[V,6]` | 原始分数中 gather 出的 6 项 |
| 3 及以后 | 对 `scores+bias` 取 Top-6 | 原始 scores 的 6 项，**不加 bias** |

哈希路由固定的是 token ID 对应的专家 ID，不是固定的路由权重；分数仍依赖输入隐藏状态。内容路由的 bias 用于改变专家选择，不参与输出加权。

被选分数归一化后乘 `route_scale`，Flash 为 1.5、Pro 为 2.5。每个 token 经过 6 个路由专家和 1 个共享专家，输出仍为 D 维。

### 8.2 专家 FFN 与截断

Flash 单个专家使用 `w1[2048,4096]`、`w3[2048,4096]`、`w2[4096,2048]`：

$$
u=\operatorname{clip}(W_3x,-10,10),\quad
g=\min(W_1x,10),\quad
E(x)=W_2\bigl(\operatorname{SiLU}(g)\odot u\bigr).
$$

注意 gate 分支只截上界，up 分支截两侧。路由权重在 `w2` 之前乘入中间激活；在线性层无 bias 的前提下与输出后乘等价。

$$y(x)=E_{\mathrm{shared}}(x)+\sum_{e\in\mathrm{Top6}}w_eE_e(x).$$

参考实现按专家逐个 gather token、计算、scatter-add，再做跨进程归约。生产部署可以使用 grouped GEMM / EP 通信融合；不能把这里的 Python 循环当作报告中吞吐的实现。

## 9. LM Head 与 MTP

### 9.1 主干输出

V4 主干结束后有独立的 `hc_head`，从 4 路残差计算 4 个汇聚系数，得到 `[B,S,D]`，再 RMSNorm。输出权重 `[V,D]` 与 Embedding 不绑定。

`ParallelHead.get_logits` 只取 `x[:,-1]`，所以参考 `Transformer.forward` 返回 `[B,129280]`。训练时所有位置的 logits 可写成 `[B,S,V]`，但不是该推理入口的返回值。

### 9.2 MTP 是额外模块

配置的 1 个 MTP Block 位于主干之外，不把 Flash 总层数改成 44。输入为主干残差状态 `[B,S,4,D]` 和下一位置的 token ID `[B,S]`：

```text
token IDs → 共享 Embedding → RMSNorm → e_proj → [B,S,D] → 在流轴广播
主干状态  → RMSNorm → h_proj                         → [B,S,4,D]
两者相加 → 一个 mHC Block（仅 SWA）→ MTP hc_head → LM Head
```

`h_proj` 沿最后一维逐流作用；没有先把 4 路求平均。MTP 复用 Embedding / LM Head 权重，但有自己的 Block、归一化与汇聚参数。

`Transformer.forward` 不自动调用 MTP；草稿生成、目标验证、接受 / 回滚循环是额外的推理逻辑。存在 MTP 权重不等于普通前向会一次返回多个已接受 token。

## 10. Prefill、Decode 与缓存大小

### 10.1 缓存内容

| 状态 | 每层逻辑形状 | 随 L 增长 |
|------|------|------|
| SWA 环形缓存 | `[B,128,512]` | 否 |
| CSA 主 KV | `[B,floor(L/4),512]` | 是 |
| CSA Indexer K | `[B,floor(L/4),128]` | 是 |
| HCA 主 KV | `[B,floor(L/128),512]` | 是 |
| Compressor 未完成状态 | KV 与 gate，取决于 r / 重叠 | 否 |

Prefill `start_pos=0` 时，核心 Attention 可直接读取本次序列的 KV，因果索引限制每个 Query 的读取范围；只把末尾 128 条按环形位置留下。Decode 每次 S=1，写入 `start_pos%128`，完成压缩分组时再追加全局 KV。

这份代码分为“首段 prefill”和“逐 token decode”两条路径，不能直接把任意 S>1 的后续 chunk 当作受支持的分块 prefill。

### 10.2 逻辑字节与部署字节分开计算

若全部缓存按 BF16 存储，单个共享 KV 为 `512×2=1024` 字节，**没有额外的 K/V 双倍因子**。Flash 全局缓存的简化估算为：

$$
M_{\mathrm{global}}=B\left[
21\left\lfloor\frac L4\right\rfloor(512+128)
+20\left\lfloor\frac L{128}\right\rfloor512
\right]\times2.
$$

SWA 固定部分为 `B×43×128×512×2` 字节；还需另加 Compressor 状态、运行时工作区和权重。

实际部署的主 KV 非 RoPE 448 维使用 FP8，RoPE 64 维使用 BF16；Indexer Q/K 使用 FP4。元数据 scale、分块对齐也占空间。参考实现的多处 `act_quant(..., inplace=True)` / `fp4_act_quant(..., True)` 是量化再反量化模拟，缓冲仍可为 BF16，不能把 Python 张量大小直接当成低位缓存字节数。

### 10.3 报告与参考代码的边界

| 项目 | 参考代码可直接确认 | 报告 / 部署层面 |
|------|------|------|
| mHC | 多个 PyTorch 操作与 Sinkhorn kernel | 可融合减少流量 |
| 稀疏 Attention | TileLang kernel 读取索引指向的 KV | 与分页、块布局共同优化 |
| Indexer | 显式计算全局索引分数 | 需要高效低精度算子与长上下文调度 |
| 缓存量化 | 支持数值模拟和量化 GEMM | 持久化格式、scale、对齐另计 |
| MTP | 模块前向存在 | 完整推测解码调度需另接入 |

Muon 属于训练优化器，不是推理 Block 的新分支；`inference/model.py` 也不包含报告中的完整预训练、RL、OPD 流程。

## 11. 维度与因果边界检查

下面是独立的小维度 PyTorch 检查，只验证分组输出和压缩可见性，不加载权重，也不模拟 FP4 数值。

```python
import torch

# 保留 H/G=8 的分组关系，用小维度检查 einsum 的轴。
B, S, H, d, G, Ro, D = 2, 9, 16, 8, 2, 5, 12
o = torch.randn(B, S, H, d)
wo_a = torch.randn(G, Ro, (H // G) * d)
grouped = o.reshape(B, S, G, -1)
middle = torch.einsum("bsgd,grd->bsgr", grouped, wo_a)
out = middle.flatten(2) @ torch.randn(G * Ro, D)
assert out.shape == (B, S, D)

ratio = 4
visible = torch.arange(1, S + 1) // ratio
assert visible.tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2]
# 第 j 条压缩向量在其分组末尾完成，不能提前读取。
for t in range(S):
    for j in range(int(visible[t])):
        assert (j + 1) * ratio - 1 <= t
```

## 参考资料

- [DeepSeek-V4 技术报告，固定 v1](https://arxiv.org/html/2606.19348v1)
- [Flash 官方代码与配置，固定 revision](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/60d8d70770c6776ff598c94bb586a859a38244f1)
- [Pro 官方代码与配置，固定 revision](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/b5968e9190ef611bbf34a7229255be88a0e937c1)
- [DeepSeek V4.1 Flash 模型结构：代码与技术报告对照](../deepseek-v41-architecture/index.md)
