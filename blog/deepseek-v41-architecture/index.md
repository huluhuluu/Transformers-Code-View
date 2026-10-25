---
title: "DeepSeek V4.1 Flash 模型结构：代码与技术报告对照"
date: 2026-10-25T12:10:00+08:00
lastmod: 2026-10-25T12:10:00+08:00
draft: false
description: "对照官方代码与技术报告，梳理 CED、CSA2 跨层复用、分层索引、Single-Pass mHC、Engram、视觉输入、DSpark 与缓存字节数"
slug: "deepseek-v41-architecture-code-report"
tags: ["deepseek", "llm", "模型结构", "source_code", "attention", "moe", "多模态"]
categories: ["source_code"]
comments: true
math: true
---

# DeepSeek V4.1 Flash 模型结构：代码与技术报告对照

- [DeepSeek V4.1 Flash 模型结构：代码与技术报告对照](#deepseek-v41-flash-模型结构代码与技术报告对照)
  - [1. 资料与版本](#1-资料与版本)
  - [2. 与 V4 Flash 的配置差异](#2-与-v4-flash-的配置差异)
  - [3. 整体结构与 CED](#3-整体结构与-ced)
    - [3.1 文本和图像进入同一条残差流](#31-文本和图像进入同一条残差流)
    - [3.2 Decoder 的全局 KV 由 encoder 输出构造](#32-decoder-的全局-kv-由-encoder-输出构造)
    - [3.3 Prefill 节省依赖 SWA 状态的处理](#33-prefill-节省依赖-swa-状态的处理)
  - [4. CSA2：哪些层生成，哪些层复用](#4-csa2哪些层生成哪些层复用)
    - [4.1 三种模式](#41-三种模式)
    - [4.2 40 层的实际分配](#42-40-层的实际分配)
    - [4.3 每层 Query 和局部 KV 的维度](#43-每层-query-和局部-kv-的维度)
  - [5. 主 KV 与 Indexer 的生成](#5-主-kv-与-indexer-的生成)
    - [5.1 r=2 的非重叠池化](#51-r2-的非重叠池化)
    - [5.2 r=1 不做池化](#52-r1-不做池化)
    - [5.3 Indexer K 从主 latent 投影](#53-indexer-k-从主-latent-投影)
  - [6. 分层稀疏索引](#6-分层稀疏索引)
    - [6.1 候选池不是最终 Top-K](#61-候选池不是最终-top-k)
    - [6.2 参考实现的成本差异](#62-参考实现的成本差异)
  - [7. Single-Pass mHC](#7-single-pass-mhc)
    - [7.1 pre 系数沿子层传递](#71-pre-系数沿子层传递)
    - [7.2 为什么利于融合](#72-为什么利于融合)
  - [8. Engram：查表记忆如何写入残差](#8-engram查表记忆如何写入残差)
    - [8.1 地址来自 token n-gram](#81-地址来自-token-n-gram)
    - [8.2 查表、投影与门控维度](#82-查表投影与门控维度)
    - [8.3 196B 从哪里来](#83-196b-从哪里来)
  - [9. 视觉输入与 MoE](#9-视觉输入与-moe)
    - [9.1 ViT 与 Aligner](#91-vit-与-aligner)
    - [9.2 文本与图像分别校正专家选择](#92-文本与图像分别校正专家选择)
  - [10. DSpark 草稿分支](#10-dspark-草稿分支)
    - [10.1 读取哪些主干状态](#101-读取哪些主干状态)
    - [10.2 三个 stage 与两个输出头](#102-三个-stage-与两个输出头)
    - [10.3 模块前向与调度的区别](#103-模块前向与调度的区别)
  - [11. KV 缓存：复算 890 字节/token](#11-kv-缓存复算-890-字节token)
    - [11.1 各类条目的位宽](#111-各类条目的位宽)
    - [11.2 全局缓存为什么是 890](#112-全局缓存为什么是-890)
    - [11.3 固定状态与参考代码分配](#113-固定状态与参考代码分配)
  - [12. Bounded Replay 与持久缓存](#12-bounded-replay-与持久缓存)
  - [13. 可复核检查与实现边界](#13-可复核检查与实现边界)
    - [13.1 配置、模式与字节数检查](#131-配置模式与字节数检查)
    - [13.2 阅读代码时保留的区分](#132-阅读代码时保留的区分)
  - [参考资料](#参考资料)

V4.1 Flash 同时改变了全局 KV 的来源、跨层复用方式和局部状态恢复策略。先看整体计算图，再沿 Attention、残差流、Engram、视觉输入和草稿模块逐项对照。V4 的基础结构见 [DeepSeek V4 模型结构](../deepseek-v4-architecture/index.md)。

## 1. 资料与版本

本文范围是官方公开的 **DeepSeek-V4.1-Flash**，不推测未在下列资料中定义的 V4.1 Pro。核对日期为 2026-10-25，固定模型 revision：

```text
314113f8a7dadb388215396ba5fbee2c610a04d6
```

技术报告为 [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf)。文中页码按 PDF 页序，章节按报告编号。

| 内容 | 技术报告 | 官方参考文件 |
|------|------|------|
| 发布尺寸与模块开关 | §2.1 | [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json)、[inference/config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/config.json) |
| CED、CSA2、层间状态 | §2.2、§2.3 | [Attention 与 SharedAttentionRuntime](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L614) |
| 分层索引 | §2.3.2 | [Indexer、select_candidate_blocks](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L488) |
| Single-Pass mHC | §2.4.1 | [Block](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L909) |
| Engram | §2.4.2 | [Engram](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L296)、[engram.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py) |
| DSpark | §2.4.3 | [DSparkAttention / DSparkBlock](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1034) |
| 视觉编码与对齐 | §2.1.1 | [vision.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/vision.py)、[image_processor.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/image_processor.py) |
| 量化与核心算子 | §2.4.4 | [kernel.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py) |
| Bounded Replay 与持久缓存 | §3.2.1、§3.2.2 | 部署策略，参考前向没有实现完整恢复调度 |

另核对 `DeepSeek-V4.1-Flash-1017` 的 revision `1bae0e1088993b9b82de08f59de5be5a34e42170`：其 [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/config.json) 与本文版本相同。这里不据此推断两套权重数值相同。

下文 B 为 batch，S 为本次 token 数，L 为含历史的总长度，T=B×S；默认使用未切分的逻辑维度，权重按 `[out,in]` 记。`config.json` 的文本参数位于 `text_config`，视觉参数位于 `vision_config`；不能沿用 V4 的顶层字段读取方式。

## 2. 与 V4 Flash 的配置差异

| 项目 | V4 Flash | V4.1 Flash |
|------|------|------|
| 文本主干 | 43 层 | 40 层：20 encoder + 20 decoder |
| D | 4096 | 5120 |
| H / d / RoPE 维度 | 64 / 512 / 64 | 64 / 512 / 64 |
| Rq / G / Ro | 1024 / 8 / 1024 | 1280 / 8 / 1024 |
| mHC 流数 | 4 | 4，改为 Single-Pass |
| 全局压缩比 | CSA=4、HCA=128 | encoder=2、decoder=1 |
| 主 KV 来源 | 各层独立 | 仅 2、8、14、20 层创建 |
| Indexer Q heads / head_dim | 64 / 128 | 32 / 128 |
| Top-K / SWA 长度 | 512 / 128 | 512 / 128 |
| 路由专家 / 每 token 激活 | 256 / 6 | 384 / 6 |
| 共享专家 / 专家中间宽度 | 1 / 2048 | 1 / 2304 |
| 早期哈希 MoE 路由 | 前 3 层 | 无此分支，全部为内容路由 |
| 条件记忆 | 无 Engram | 1、14 层，约 196B 额外参数 |
| 草稿模块 | 1 层 MTP | 3 层 DSpark，5 个草稿位置 |
| 视觉模块 | 此处参考模型为文本 | 32 层 ViT + Aligner |
| RMSNorm epsilon | `1e-6` | 文本主干 `1e-20`；hc_eps 仍 `1e-6` |

报告口径为 **552B backbone + 196B Engram**；8B / 16B 是 prefill / decode 激活参数的约数。552B 不应再被写成“含 Engram 的总参数”；稀疏查表也不能按整张表都参加一次矩阵乘法计算。

## 3. 整体结构与 CED

![V4.1 Flash 的多模态输入、CED 与草稿分支](images/v41-overview.png "图 1：根据报告 §2 和参考 Transformer 整理；虚线标出部署优化与参考前向的区别。")

### 3.1 文本和图像进入同一条残差流

文字 ID 先得到 `[B,S,5120]`；图像经 ViT / Aligner 后替换对应占位位置。随后扩展为 `[B,S,4,5120]`，进入 40 个 Block。Engram 在第 1、14 层 Block 之前加到残差流。

主干输出使用最后传下来的 `pre_mix[B,S,4]` 汇聚为 `[B,S,5120]`，再 RMSNorm 和 LM Head。V4.1 不再使用 V4 那套独立的最终 `hc_head_fn`。

### 3.2 Decoder 的全局 KV 由 encoder 输出构造

层号采用 0-based：encoder 为 0–19，decoder 为 20–39。Decoder 的 Query 和局部 SWA KV 仍随当前层更新；全局 KV 从 encoder 最终表示投影生成，并由 decoder 多层共享。

代码中第 20 层是 decoder 唯一的 Full 层，其 Compressor 使用第 19 层结束后传入的分支表示；后续 decoder 层读取共享缓存。所谓“encoder”仍有因果约束，不是允许看到未来的双向文本编码器。

### 3.3 Prefill 节省依赖 SWA 状态的处理

仅构造 decoder 全局 KV 不需要对所有 prompt token 跑完整 decoder，但生成前还需要每层局部 SWA 状态。报告的部署方式是：encoder 处理完整 prompt；decoder 用末尾 W=128 个位置做 Bounded Replay，补齐局部状态。

$$
C_{\mathrm{prefill}}\sim O(20L+20W),\qquad L\gg W.
$$

这是层级 token 处理量的简化表示，不是完整 FLOPs 公式。它解释 8B / 16B 的两个激活口径；新生成的 token 仍通过全部 40 层。

**固定版本的 `Transformer.forward` 仍对输入序列遍历全部 40 层**。它演示可计算的参考路径，没有把 CED 的尾段 replay 调度接入前向，不能用这段循环直接复现报告的 prefill 成本。

## 4. CSA2：哪些层生成，哪些层复用

![CSA2 的 Full、Reindex 和 Reuse 三种模式](images/v41-csa2.png "图 2：绿色为本层生成，黄色为共享 KV / Indexer K，红色为复用的 Top-K；每层仍计算自己的 Q 与 SWA KV。")

### 4.1 三种模式

| 模式 | 主 KV | Indexer K | Indexer Q / 打分 | Top-K |
|------|------|------|------|------|
| Full | 本层生成 | 由本层的未旋转主 latent 投影 | 本层计算 | 本层产生 |
| Reindex | 复用最近 Full 层 | 复用同一来源 | 本层计算 | 重新选择 |
| Reuse | 复用最近 Full 层 | 无需新建 | 不运行 | 复用最近一次选择 |

三种模式都重新计算主 Query、SWA KV 和核心 Attention。Reuse 不是复用 Attention 输出。

`SharedAttentionRuntime` 的四个槽分别传递 `compress_kv`、`index_k`、`topk_idxs`、`candidates`。这些槽是一次按层执行时的共享引用；历史缓存实际归各 source 层的 buffer 所有，并不是全模型只有一个会反复覆盖的历史 KV 张量。

### 4.2 40 层的实际分配

| 范围 / 层号 | r | 模式 | 主 KV 来源 | Top-K 来源 |
|------|------|------|------|------|
| 0–1 | 0 | 仅 SWA | — | — |
| 2、8、14 | 2 | Full | 本层 | 本层 |
| 3–7、9–13、15–19 | 2 | Reuse | 分别为 2、8、14 | 分别为 2、8、14 |
| 20 | 1 | Full | encoder 输出经本层投影 | 20 |
| 24、28、32、36 | 1 | Reindex | 20 | 本层 |
| 其余 21–39 层 | 1 | Reuse | 20 | 最近的 20 / 24 / 28 / 32 / 36 |

全网共有 4 个 Full、4 个 Reindex、30 个 Reuse 和 2 个 SWA 层。配置末尾另有 3 个 r=0，供 DSpark 使用，不计入 40 层主干。

### 4.3 每层 Query 和局部 KV 的维度

| 操作 | 权重 / 中间值 | 输出 |
|------|------|------|
| 分支输入 | — | `[B,S,5120]` |
| `wq_a` + `q_norm` | `[1280,5120]` | `[B,S,1280]` |
| `wq_b` + 拆 head | `[32768,1280]` | `[B,S,64,512]` |
| 局部 `wkv` + `kv_norm` | `[512,5120]` | `[B,S,512]` |
| 核心 Attention | 共享 K=V，最多 128+512 条 | `[B,S,64,512]` |
| 分组 `wo_a` | `[8,1024,4096]` | `[B,S,8,1024]` |
| `wo_b` | `[5120,8192]` | `[B,S,5120]` |

参考 V4.1 前向没有 V4 在 `wq_b` 后额外做的逐 head 无仿射 RMS 归一化，不应把 V4 的该行代码照抄过来。部分 RoPE、Attention sink、输出逆 RoPE 和分组 O 投影仍保留。

## 5. 主 KV 与 Indexer 的生成

### 5.1 r=2 的非重叠池化

Full 层 2、8、14 的 Compressor 将 X 分别投影为 `kv[B,S,512]` 和 `score[B,S,512]`，按相邻两个位置池化。没有 V4 的双路重叠结构，也没有 `ape`。

$$
c_{j,k}=\sum_{u=0}^{1}\operatorname{softmax}_{u}(g_{2j+u,k})v_{2j+u,k}.
$$

每个通道独立产生两个 gate 权重。只在分组完成后增加一条缓存，长度为 `floor(L/2)`；单步 decode 的未完成状态留在 source 层。

### 5.2 r=1 不做池化

第 20 层每个输入位置直接经 `wkv` 和 RMSNorm 产生一条 `[512]` latent，没有 `wgate`，也没有部分分组状态。因此 decoder 的全局序列长度是 L；这里依靠层间共享与 Top-K 控制成本，不能再写成“所有层都压缩一半”。

### 5.3 Indexer K 从主 latent 投影

V4.1 不再维护 V4 那套独立的 Indexer Compressor：

```text
未旋转主 latent [B,Nr,512]
  ├─ wk [128,512] → RMSNorm → Indexer RoPE → FP4 模拟 → Indexer K [B,Nr,128]
  └─ Main RoPE → FP4 模拟 → 主 KV [B,Nr,512]
```

顺序不能交换。Indexer 先读取未旋转 latent；随后主 Attention 才原地旋转并量化它。

| Indexer 张量 | 逻辑形状 |
|------|------|
| Query 中间值 qr | `[B,S,1280]` |
| Indexer Q，32 个 head | `[B,S,32,128]` |
| head 权重 | `[B,S,32]` |
| 共享 Indexer K | `[B,Nr,128]` |
| 聚合分数 | `[B,S,Nr]` |
| 新 Top-K | `[B,S,min(512,Nr)]` |

Nr 为 `floor(L/r)`。每个 Query 只能读取已完成的分组，位置 t 的可见长度为 `floor((t+1)/r)`；r=1 时可以包含当前位置。无效条目最终变为 -1，合并索引时再加上 SWA 区域偏移。

## 6. 分层稀疏索引

### 6.1 候选池不是最终 Top-K

Decoder 第 20 层先对全部可见全局位置打分，同时产生自己的 Top-512 和一个更大的候选池：

```text
全部可见位置
  → 每 8 个位置一个 block，block 分数取最大值
  → 选择最多 2048 个 block
  → 展开为最多 16384 个候选位置
  → 供 24、28、32、36 层重新打分
  → 各自选择最终 Top-512
```

代码还把包含最新可见位置的 block 分数设为 `+inf`，确保它进入候选池；未填满的尾 block 用 `-inf` 补齐，完全不可见的 block 不保留。

候选池来自第 20 层的 block 选择，后续 Reindex 层不会用自己的 Top-512 去覆盖它。这样候选范围共享，但不同层仍能选择不同的最终全局 KV。

### 6.2 参考实现的成本差异

报告的优化实现让后续 Indexer **只对候选位置打分**，所以固定候选池下，其 decode 打分数不再随 L 增长。第一个 Full 层仍需扫描完整可见范围。

固定 revision 的参考 `Indexer.forward` 则先做：

```python
# 摘写：先计算完整分数，再用候选 mask 限制选择。
index_score = torch.einsum("bshd,btd->bsht", q, index_k)
index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
if uses_candidates:
    index_score = index_score.masked_fill(~shared_candidates, -torch.inf)
```

它体现了候选集合的语义，但仍产生全长度分数张量，没有取得“只算 16384 个候选位置”的全部计算收益。判断性能必须看实际 kernel 读取范围，不能只看后面的 mask。

## 7. Single-Pass mHC

### 7.1 pre 系数沿子层传递

残差仍为 `X[B,S,4,5120]`，混合权重 `[24,20480]`，三组系数形状仍是 pre `[B,S,4]`、post `[B,S,4]`、comb `[B,S,4,4]`。

变化在依赖关系。将 Attention / FFN 各视为一个子层 l，V4 使用本层计算的 `pre_l` 汇聚输入；V4.1 使用上一子层传来的 `pre_{l-1}`：

$$
X_{l+1}=\mathrm{comb}_l X_l+
\mathrm{post}_l F_l(\mathrm{pre}_{l-1}X_l).
$$

式中 comb 的矩阵写法表示流混合，具体张量轴仍按 `hc_post` 的输入流→输出流方向。

```mermaid
flowchart TD
    P["上一 Block 的 ffn_pre"] --> A["当前 Attention 输入汇聚"]
    X["当前残差 X"] --> MIXA["hc_attn：预测 attn_pre / post / comb"]
    X --> A
    A --> AO["Attention 输出与残差回写"]
    MIXA --> AO
    MIXA --> FP["用 attn_pre 汇聚 FFN 输入"]
    AO --> FP
    AO --> MIXF["hc_ffn：预测 ffn_pre / post / comb"]
    FP --> FO["FFN 输出与残差回写"]
    MIXF --> FO
    MIXF --> NEXT["ffn_pre 传给下一 Block"]
```

入口 `make_identity_pre_mix` 生成 `[1,0,0,0]`，第一次只选一条流；初始四条流相同。最后一层的 `ffn_pre` 用于主干输出汇聚。

### 7.2 为什么利于融合

当前残差的所有特征必须归约完成，才能得到当前层的新 pre。将输入汇聚改用旧 pre 后，可在遍历当前残差时同时完成汇聚与新系数预测，消除“先全量预测，再重读残差做汇聚”的依赖。

报告 §2.4.1 的 Mega-mHC 进一步融合残差更新、输入汇聚、系数预测、pre-norm 和 FP8 转换。参考代码仍以多个操作展示它们；`Single-Pass` 是结构允许的融合方式，不代表 `Block.forward` 已经只发射一次 kernel。

## 8. Engram：查表记忆如何写入残差

### 8.1 地址来自 token n-gram

Engram 位于 1、14 层。原始 token 先经规范化映射到 99092 个压缩 token ID，再分别构造以当前位置结束的 2 / 3 / 4-gram。每种阶数有 8 个 hash head，每个位置共查询 `3×8=24` 行。

`engram.py` 通过不同素数桶、逐层确定的乘数和 XOR 生成地址。不同 hash head 的桶区间互不重叠；跨 prefill / decode 的历史由 `NgramHashState.cache` 保留。

图像位置标为 DEAD，不参与 n-gram，回看也不能跨越图像段。这里的词表压缩只用于确定 Engram 地址，不把主模型词表从 129280 改成 99092。

### 8.2 查表、投影与门控维度

| 步骤 | 输出 |
|------|------|
| 当前模块的 hash IDs | `[B,S,24]` |
| 每行 256 维 Embedding | `[B,S,24,256]` |
| 展平 | `[B,S,6144]` |
| `wkv`，权重 `[25600,6144]` | `[B,S,25600]` |
| 拆分 key / value | key `[B,S,4,5120]`，value `[B,S,5120]` |
| 每条残差流与其 key 比较 | gate `[B,S,4]` |
| 共享 value 按 gate 写入 | 残差 `[B,S,4,5120]` |

门控不是简单的点积 sigmoid。代码对残差和 key 分别按 D 做 RMS 标准化，加入逐流可学习权重、`D^-0.5` 缩放，再对分数施加带符号平方根和 sigmoid：

$$
a_i=\sigma\left(\operatorname{sign}(s_i)\sqrt{\max(|s_i|,10^{-6})}\right),
\qquad X'_i=X_i+a_iv.
$$

四条流使用不同 gate，但共享同一个 value。Engram 在 Block 之前直接更新残差，不经过一次新的 Attention，也不代替该层 MoE。

### 8.3 196B 从哪里来

两张表分别有 384006168 和 384016682 行，每行 256 维：

$$
(384006168+384016682)\times256=196613849600.
$$

这是约 196.6B 个表项参数，不含 K/V 投影、量化 scale 和运行时元数据。每 token 每模块实际只取 24 行，即 6144 个 Embedding 元素，不能按整张表做 dense GEMM。

参考 `ParallelEngramEmbedding` 将表按行切分并做 FP8 行解码；报告还讨论了主机内存与 RDMA 预取。大表的参数容量、每 token 访问量与设备实际驻留量是三个不同指标。

## 9. 视觉输入与 MoE

### 9.1 ViT 与 Aligner

参考实现逐张图像处理。令预处理后的图像高宽为 Hp、Wp，patch 网格为 `nh=Hp/14`、`nw=Wp/14`：

| 阶段 | 输入 / 输出维度 |
|------|------|
| patch 切分 | `[nh×nw,3,14,14]` |
| PatchEmbed Linear | `588→1024` |
| 32 层 ViT | `[nh×nw,1024]` |
| ViT Attention | 16 heads，每 head 64 维，二维 RoPE |
| ViT SwiGLU | 中间宽度 2816 |
| 3×3 pixel-unshuffle | `[ceil(nh/3)×ceil(nw/3),9216]` |
| Aligner | `9216→5120→5120`，中间 GELU |
| 合并文本序列 | 图像位置替换为 `[num_visual_tokens,5120]` |

ViT 对单张图像做双向 Attention；进入语言主干后仍按整体序列做因果计算。若网格边长不是 3 的倍数，Aligner 先补齐，再用 `unfold(kernel=3,stride=3)` 合并。

仅按 Aligner 维度计算，1344×1344 对应 96×96 patches，可合并为 32×32=1024 个视觉向量。但默认预处理的 `max_image_tokens=1024` 还包含起止符和每行 newline：32×32 的总占位数为 `32×(32+1)+2=1058`，超过预算。

固定版本的 `plan_image_grid(1344,1344,...)` 实际会缩到 1302×1302，得到 93×93 patches、31×31 个视觉向量和 `31×32+2=994` 个总占位。核对输入长度时应以预处理后的网格与 token 布局为准。

### 9.2 文本与图像分别校正专家选择

每层 MoE 都是 384 选 6，加 1 个共享专家，中间宽度 2304。`sqrtsoftplus` 打分、原始分数归一化、1.5 的路由缩放、SwiGLU 截断仍保留。

`Gate` 为图像和文本保存两组 correction bias：`bias_vl` / `bias`。按模态选择 bias 后对 `scores+bias` 取 Top-6，但最终专家权重仍从不含 bias 的原始 scores 中读取。

这只改变专家选择时的负载校正，不是为图像单独建立一套专家。V4 的 `tid2eid` 前三层哈希路由在此参考实现中已经移除。

## 10. DSpark 草稿分支

### 10.1 读取哪些主干状态

参考前向在目标层 37、38、39 **调用 Block 之前**保存残差流均值，每份 `[B,S,5120]`，拼成 `main_hidden[B,S,15360]`。这里保存的是代码里的 `h.mean(dim=2)`，不是这些层最终输出，也不是 Single-Pass pre 加权汇聚后的张量。

第一个 DSpark stage 用 `main_proj[5120,15360]` 和 RMSNorm 得到主干条件向量。草稿入口把给定 token 放在第一个位置，其余 4 个位置填 `dspark_noise_token_id=128799`，形成 5 个输入位置并扩展为 4 路流。

### 10.2 三个 stage 与两个输出头

```mermaid
flowchart TD
    H["37 / 38 / 39 层入口均值拼接：15360"] --> PROJ["main_proj + RMSNorm：5120"]
    ID["给定 token + 4 个 noise：B × 5"] --> EMB["共享 Embedding：B × 5 × 4 × 5120"]
    PROJ --> CACHE["各 stage 的主干条件 SWA KV"]
    EMB --> STAGES["3 个 DSpark Block"]
    CACHE --> STAGES
    STAGES --> BASE["base logits：B × 5 × 129280"]
    BASE --> MARKOV["逐位置加入 Markov bias 并采样"]
    MARKOV --> IDS["给定 token + 5 个候选：B × 6"]
    STAGES --> CONF["hidden 5120 + Markov embedding 256"]
    MARKOV --> CONF
    CONF --> SCORE["confidence logits：B × 5"]
```

每个 DSpark stage 的路由专家为 128 选 3，加 1 个共享专家，不沿用主干的 384 选 6。Attention 只用 128 长度 SWA，不接全局压缩分支。

base logits 的 5 个位置由三个 Transformer stage 并行处理；轻量 Markov head 再沿候选位置依次加入词表 bias，建立候选 token 之间的依赖。因此“并行草稿位置”不等于所有候选都完全独立采样。

`get_dspark_topk_idxs` 让每个草稿 Query 都能访问窗口和这 5 个草稿位置，不对草稿块施加主干那样的逐位置三角 mask。它是草稿模块的计算结构；最终输出仍须经过目标模型验证。

Markov head 使用 `[V,256]` 的 Embedding 和 `[V,256]` 的输出权重。Confidence head 输入为 `5120+256=5376` 维，输出每位置一个原始分数；代码未在该 head 内施加 sigmoid，不能直接把返回值叫作已经校准的接受概率。

### 10.3 模块前向与调度的区别

`forward_spec` 的 decode 返回 `(output_ids, logits, confidence)`，形状分别为 `[B,6]`、`[B,5,V]`、`[B,5]`；`output_ids[:,0]` 是输入给定 token，并非新增草稿。首次 prefill 调用仅初始化 stage 的窗口状态，返回 None。

报告用置信度与引擎吞吐曲线选择验证长度。参考 `generate.py` 没有接入完整的 confidence-scheduled verification 循环；只调用 `forward_spec` 不能保证目标分布验证、拒绝后回滚与吞吐提升都已实现。

## 11. KV 缓存：复算 890 字节/token

### 11.1 各类条目的位宽

报告 §2.4.4 的部署格式与 `kernel.py` 的量化参数一致：

| 项目 | 逻辑宽度 | 数值与 scale | 每条字节数 |
|------|------|------|------|
| 主 KV | 512 | E2M1 FP4，每 16 个值一个 E4M3 scale | `512/2+512/16=288` |
| Indexer K | 128 | FP4，每 32 个值一个 UE8M0 scale | `128/2+128/32=68` |
| SWA KV | 512 | FP8，每 32 个值一个 scale，按参考参数估算 | `512+512/32=528` |

主 KV 的 RoPE / 非 RoPE 通道统一量化，发生在 RoPE 之后。与 NVFP4 的相似之处是 E2M1 和 E4M3 分组 scale；报告省略了第二级全局 scale，不能直接套用另一种完整格式的字节布局。

### 11.2 全局缓存为什么是 890

只有 source 层存全局 KV 和 Indexer K：2、8、14 层各 `floor(L/2)` 条，第 20 层 L 条。忽略末尾奇数位置与对齐，平均每个原始 token 是：

$$
\left(3\times\frac12+1\right)\times(288+68)
=2.5\times356
=\boxed{890\ \mathrm{bytes/token}}.
$$

该口径包含主 KV 与 Indexer K，不包含 SWA、临时 Query / Top-K、压缩状态、分页元数据和权重。不能再乘 40 层，也不能为共享 K=V 再乘 2。

### 11.3 固定状态与参考代码分配

40 层 SWA 在 W=128 时，按上表格式估算为 `40×128×528=2703360` 字节/序列，约 2.58 MiB，和 L 无关；三个 DSpark 窗口及其他状态另计。

参考实现中 `window_kv_cache`、`compress_kv_cache`、`k_cache` 用默认浮点 dtype 分配；调用带 `inplace=True` 的量化函数后，仍将反量化值写回原张量。因此 **890 是部署压缩布局的字节数，不是该 Python 参考程序 BF16 buffer 的实际占用**。

可以从代码验证计算路径与量化误差，内存收益还要核对引擎真正分配的 dtype、打包、scale 和对齐。

## 12. Bounded Replay 与持久缓存

报告区分长期保存的全局 KV 与短期使用的 SWA 状态。SWA 不再写入长期持久缓存，活跃会话的局部状态可留在短 TTL 内存池，缺失时回放。

| 场景 | 复用内容 | 重算内容 |
|------|------|------|
| encoder 全局命中、SWA 缺失 | 已保存全局 KV | 前缀末尾 128 token 的 SWA；新增后缀正常计算 |
| decoder prefill | 从 encoder 输出构造全局 KV | 末尾 128 token 经过 decoder，生成局部 SWA |

回放从位置 s 开始时，SWA 对位置 i 只看 `[max(s,i-W+1),i]`。它截断了更早层级依赖，**是近似恢复**，不是与完整前向逐位相同的优化。已命中的全局 KV 不在回放过程中重写。

报告的持久缓存约降为 V4 Flash 的 1/8，包含两方面：全局缓存约降到 1/4，以及不再长期保存原先占较大容量的 SWA。这个比例依赖报告的服务负载与存储口径，不能用来推断任意程序总显存或模型权重大小降到 1/8。

## 13. 可复核检查与实现边界

### 13.1 配置、模式与字节数检查

下面脚本只读取官方小型配置，不加载模型权重。将 `config.json` 放在当前目录即可运行。

```python
import json
from collections import Counter
from pathlib import Path

c = json.loads(Path("config.json").read_text(encoding="utf-8"))["text_config"]
kv_sources = set(c["kv_source_layer_ids"])
index_sources = set(c["index_source_layer_ids"])
ratios = c["compress_ratios"][:c["num_hidden_layers"]]
modes = ["SWA" if r == 0 else
         "Full" if i in kv_sources else
         "Reindex" if i in index_sources else "Reuse"
         for i, r in enumerate(ratios)]
assert Counter(modes) == {"SWA": 2, "Full": 4, "Reindex": 4, "Reuse": 30}

main_bytes = 512 // 2 + 512 // 16
index_bytes = 128 // 2 + 128 // 32
bytes_per_token = sum(1 / ratios[i] for i in kv_sources) * (main_bytes + index_bytes)
assert bytes_per_token == 890

engram_elements = sum(c["engram_num_embeddings"]) * c["engram_head_dim"]
assert engram_elements == 196613849600
```

### 13.2 阅读代码时保留的区分

| 内容 | 已在参考代码中体现 | 需要单独核对的部署实现 |
|------|------|------|
| CED / CSA2 | source 层生成与跨层共享 | encoder-only 长 prompt + decoder 尾段 replay |
| 分层索引 | 候选 block 选择、候选 mask | 只对候选地址打分的稀疏 kernel |
| Single-Pass mHC | 使用上一子层 pre | Mega-mHC 融合 kernel |
| KV FP4 | 分组 scale 与量化模拟 | 真正压缩的缓存页与访问路径 |
| DSpark | 草稿模块、Markov / confidence head | 目标验证、接受回滚、负载感知调度 |
| Engram | 哈希地址、表查询与门控 | 主机表驻留、RDMA 预取和流水重叠 |

以上检查覆盖配置、局部计算与图文对应关系，不代表在本机运行过 552B 主干或复现了报告的服务性能。

## 参考资料

- [V4.1 Flash 技术报告，固定 revision](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf)
- [V4.1 Flash 官方推理代码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6/inference)
- [V4.1 Flash 官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md)
- [DeepSeek V4 模型结构：代码与技术报告对照](../deepseek-v4-architecture/index.md)
