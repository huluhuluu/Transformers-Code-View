# TRANSFORMERS_CODE_VIEW

LLM 模型结构与源码阅读笔记。对照技术报告、发布配置和官方代码，整理模块计算、输入输出维度与推理路径；同时保留 Hugging Face Transformers 的 Qwen3 源码阅读系列。

## 目录

### 模型结构

| 文章 | 说明 | 状态 |
|------|------|------|
| [DeepSeek V4 模型结构：代码与技术报告对照](./blog/deepseek-v4-architecture/index.md) | Flash / Pro、mHC、CSA / HCA、共享 KV、MoE、MTP 与缓存维度 | ✅ 已完成 |
| [DeepSeek V4.1 Flash 模型结构：代码与技术报告对照](./blog/deepseek-v41-architecture/index.md) | CED、CSA2、分层索引、Single-Pass mHC、Engram、视觉输入、DSpark 与 KV 字节数 | ✅ 已完成 |

### Qwen3 与 Transformers

| 文章 | 说明 | 状态 |
|------|------|------|
| [Qwen3 代码阅读: Module Construction](./blog/module-construction/index.md) | 从 `config`、注册表到完整模型对象的构建流程 | 🚧 TODO |
| [Qwen3 代码阅读: Attention 机制](./blog/attention-mechanisms/index.md) | `MHA/GQA`、`RoPE`、`QK Norm` 与 `FlashAttention/SDPA` | 🚧 TODO |
| [Qwen3 代码阅读: KV Cache](./blog/kv-cache/index.md) | 自回归生成中的缓存结构、更新策略与推理路径 | 🚧 TODO |
| [Qwen3 代码阅读: Fine Tune and Loss](./blog/finetune-and-loss/index.md) | `CausalLM Loss` 计算与 `LoRA/QLoRA` 微调接入 | 🚧 TODO |

## 仓库结构

```text
blog/
├── module-construction/   # draft: 模型构建流程
├── attention-mechanisms/  # draft: 注意力实现与后端切换
├── kv-cache/              # draft: KV Cache 推理逻辑
├── finetune-and-loss/     # draft: Loss 计算与微调训练
├── deepseek-v4-architecture/   # V4 Flash / Pro：报告、代码、维度与结构图
└── deepseek-v41-architecture/  # V4.1 Flash：CED、CSA2、Engram 与草稿分支
```

## 阅读顺序

1. DeepSeek 先读 V4，再读 V4.1，对照全局 KV 来源、残差依赖与缓存布局的变化。
2. Qwen3 按模型构建、Attention、KV Cache、训练与 Loss 顺序阅读。

## 说明

- DeepSeek 两篇为正式文章，包含结构配图、固定源码 revision、报告章节和维度表。
- Qwen3 四篇仍处于重构阶段，保持 `draft: true`。
- 报告中的部署方案与参考代码的实现范围分别说明，局部检查不等同于完整模型性能复现。
