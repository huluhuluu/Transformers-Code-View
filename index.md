---
title: "LLM 模型结构与源码解析"
date: 2026-04-01T15:30:00+08:00
lastmod: 2026-10-25T12:20:00+08:00
draft: false
description: "对照代码与技术报告梳理 DeepSeek V4 / V4.1 模型结构，并整理 Qwen3 的 Transformers 源码"
slug: "transformers-code-view"
tags: ["source_code"]
categories: ["source_code"]
build:
  list: never

comments: true
math: true
---

# LLM 模型结构与源码解析

对照技术报告、发布配置和官方代码，整理 LLM 的模块计算、输入输出维度与推理路径。DeepSeek 系列从模型结构展开，Qwen3 系列沿 Hugging Face Transformers 的调用链阅读。

## 系列目录

### 模型结构

| 文章 | 说明 | 状态 |
|------|------|------|
| [DeepSeek V4 模型结构：代码与技术报告对照](./blog/deepseek-v4-architecture/index.md) | Flash / Pro、mHC、CSA / HCA、共享 KV、MoE、MTP 与缓存维度 | ✅ 已完成 |
| [DeepSeek V4.1 Flash 模型结构：代码与技术报告对照](./blog/deepseek-v41-architecture/index.md) | CED、CSA2、分层索引、Single-Pass mHC、Engram、视觉输入、DSpark 与 KV 字节数 | ✅ 已完成 |

### Qwen3 与 Transformers

| 文章 | 说明 | 状态 |
|------|------|------|
| Qwen3 代码阅读: Module Construction | 从 `config`、`model class` 到完整 `CausalLM` 模型的构建流程 | 🚧 TODO |
| Qwen3 代码阅读: Attention 机制 | `MHA/GQA`、`RoPE`、`QK Norm` 与 `FlashAttention/SDPA` 后端切换 | 🚧 TODO |
| Qwen3 代码阅读: KV Cache | 自回归推理中 `KV Cache` 的缓存结构、更新逻辑与推理路径 | 🚧 TODO |
| Qwen3 代码阅读: Fine Tune and Loss | `CausalLM` 的 `Loss` 计算、训练入口，以及 `LoRA/QLoRA` 微调接入点 | 🚧 TODO |

## 阅读建议

1. DeepSeek 先读 V4，再读 V4.1，对照全局 KV 来源、残差依赖与缓存布局的变化。
2. Qwen3 按模型构建、Attention、KV Cache、训练与 Loss 顺序阅读；四篇仍为草稿。

图示与维度使用未切分的逻辑形状，源码链接固定 revision。报告中的部署优化与参考实现分别说明。

Qwen3 草稿可从 [仓库目录](https://github.com/huluhuluu/transformers-code-view) 阅读，发布后再开放站内入口。

## 参考资源

- [Transformers 官方文档](https://huggingface.co/docs/transformers/)
- [Transformers GitHub](https://github.com/huggingface/transformers)
- [Qwen3 模型卡](https://huggingface.co/Qwen/Qwen3-8B)
- [DeepSeek V4 技术报告](https://arxiv.org/html/2606.19348v1)
- [DeepSeek V4.1 Flash 官方模型](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
