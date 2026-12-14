# 《大模型推理原理与优化》课程路线

这套课面向已经参与推理系统研发、但没有系统学过模型原理的工程师。课程只保留会反复用于工程判断的模型主线，不追求收齐所有术语。

课程从用户输入出发，最后回到推理优化：

```text
文本输入与模型向量
→ Decoder Layer 的结构与计算
→ Attention 与上下文信息
→ Gated DeltaNet 的状态更新
→ Dense FFN 与 MoE
→ Prefill、Decode 与请求状态
→ 多模态输入与视觉编码
→ 配置字段与资源估算
→ 推理优化的收益、成本与验证
```

## 课程依赖关系

推理系统里的很多概念互相依赖。还没分清 Token ID、Embedding 和隐藏状态，就很难理解 Q、K、V 从哪里来；没算过 Attention，也很难说明 KV Cache 保存了什么；不知道 Dense 和 MoE 的结构差异，就无法判断 TP、EP 或量化改变了哪部分成本。

第 0 至第 6 课构成连续主线：

```text
第 0 课  张量、shape 与基础计算
第 1 课  下一个 token 的生成过程
第 2 课  Decoder Layer 的结构与计算
第 3 课  Full Attention 的计算原理
第 4 课  Gated DeltaNet 的状态更新机制
第 5 课  Dense FFN 与 MoE 的结构差异
第 6 课  自回归推理的执行阶段与状态复用
```

第 0 课补足张量与基础计算知识；第 1、2 课建立生成链路和 Decoder Layer 骨架；第 3 至第 5 课展开层内主要模块；第 6 课再说明这些模块在 Prefill 和 Decode 中怎样运行。第 7 课加入图片输入，第 8、9 课集中练习资源估算和优化判断。

第 10 至第 12 课组成 Qwen3.8-Flash-Next 进阶专题：

```text
第 10 课  Gated Residual 与 Decoder Layer 数据流
第 11 课  Qwen Sparse Attention 的计算过程
第 12 课  N-gram Embedding 与推理状态
```

三课分别接续第 2 课的残差连接、第 3 课的 Attention 计算，以及第 6、8 课的请求状态和资源估算。第 13 课用 Qwen4-35B-A3B 串起这三项结构：先跟踪一个 token 经过前四层，再根据权重索引和缓存布局判断显存是否够用。

## 贯穿课程的分析主线

遇到任何新算子或模型结构，都可以先问三件事：

| 问题 | 需要看什么 | 为什么与推理有关 |
| --- | --- | --- |
| 当前数据表示什么？ | Token ID、Embedding、隐藏状态、Logit、概率 | 避免把不同阶段的张量和指标混为一谈 |
| 信息怎样混合？ | Token Mixer 跨 token；FFN 在单个 token 内加工特征 | 找到模型计算和能力来自哪里 |
| 哪些历史结果要保留？ | KV Cache、卷积状态、递归状态 | 判断显存、并发和逐 token 延迟 |

## 课程目录与学习目标

| 课次 | 主题 | 学习目标 |
| ---: | --- | --- |
| [0](lessons/00-math-and-tensors.md) | 张量与模型计算基础 | 根据输入、运算和输出推导 shape |
| [1](lessons/01-text-to-next-token.md) | 大模型生成下一个 token 的过程 | 区分文本、Token ID、向量、Logit 和概率，解释因果训练目标以及训练与生成的数据依赖 |
| [2](lessons/02-inside-a-decoder-layer.md) | Decoder Layer 的结构与计算 | 解释 RMSNorm、Token Mixer、残差和 SwiGLU FFN |
| [3](lessons/03-attention.md) | Attention 的计算原理 | 手算 QK 点积、因果遮罩、Softmax 和 V 的加权求和 |
| [4](lessons/04-gated-deltanet.md) | Gated DeltaNet 的状态更新机制 | 解释状态矩阵、Delta Rule、门控和因果卷积 |
| [5](lessons/05-dense-and-moe.md) | Dense FFN 与 MoE 的结构差异 | 解释路由器、Top-K、共享专家、总参数和激活参数 |
| [6](lessons/06-inference-phases-and-state-reuse.md) | 自回归推理的执行阶段与状态复用 | 解释 Prefill、Decode、KV Cache 和固定状态的生命周期 |
| [7](lessons/07-multimodal-input.md) | 多模态输入与视觉编码 | 从像素、Patch 和视觉编码器推导到 `[B,T,H]` |
| [8](lessons/08-config-and-sizing.md) | 模型配置与资源估算 | 区分保存、计算与累加 dtype，估算参数、权重、请求状态和计算量 |
| [9](lessons/09-optimization-judgment.md) | 推理优化的分析与评估 | 比较常见优化和并行策略，估算端到端上限并设计验证实验 |
| [10](lessons/10-gated-residual.md) | Gated Residual 与 Decoder Layer 数据流 | 手算 GR Read/Write，区分跨层残差支路与跨 token 请求状态 |
| [11](lessons/11-qwen-sparse-attention.md) | Qwen Sparse Attention 的计算过程 | 解释微块压缩、索引器、Top-K 和核心 Attention 的分工 |
| [12](lessons/12-ngram-embedding.md) | N-gram Embedding 与推理状态 | 手算哈希查表和 PLE 注入，汇总新结构的参数与请求状态 |
| [13](lessons/13-qwen4-inference.md) | Qwen4-35B-A3B 的模型结构与推理开销 | 区分支路数和专家分配次数，对比权重与不同请求组合的缓存需求 |

完成第 0～9 课后，可以先阅读使用 Qwen3.5-9B 的[长上下文扩容评审](capstone.md)，或直接进入第 10～13 课。

## 配套实验与补充专题

这两份材料沿用主课知识，不另设课次：

| 阅读位置 | 材料 | 计算内容 |
| --- | --- | --- |
| 第 6 课之后 | [Decoder 前向计算与逐步生成](supplements/full-forward.md) | 跟踪两层模型的生成与缓存，比较改变前文、追加未来 token 和复用缓存的结果 |
| 第 8、9 课之间 | [数值精度与量化基础](supplements/precision-and-quantization.md) | 手算整数编码、反量化和分组 Scale，比较同一个 Linear 的输出误差 |

第 9 课的 TP 小节另有矩阵切分示例，解释如何拼接输出分片、如何合并输入分片产生的部分和，以及 FFN 哪些计算可以继续在分片上执行。

## 教学示例与真实模型

第一次解释计算时，课程会把向量缩到 2 至 4 维，把 token 或专家缩到几个，并说明省略了哪些真实模型组件。同一段推导沿用相同输入和符号：

```text
先算一个 token 或一个位置
→ 用同一组数字推广到矩阵和 batch
→ 写出通用 shape
→ 代入对应 Qwen 模型的真实配置
→ 推出显存、计算、访存或通信影响
```

课程使用五个模型版本：

- Qwen3.5-9B-Base 用于核对 Dense 架构、层数和 shape；
- post-trained Qwen3.5-9B 用于 Chat Template、Tokenizer、多模态输入和生成行为；
- Qwen3.5-35B-A3B 用于 MoE、总参数和激活参数；
- Qwen3.8-Flash-Next 用于 GR、QSA、N-gram Embedding 和新请求状态；
- Qwen4-35B-A3B 用于分析完整模型的推理开销，与 Qwen3.5-35B-A3B 对照。

涉及配置、实现或真实数字时，正文会链接到固定 revision。教学用数值会明确说明，不会伪装成真实模型输出。

## 课程范围

本课程不展开以下主题：

- 除因果语言模型目标外的训练细节、反向传播、优化器和完整概率论；
- CUDA ISA、PTX 和 Kernel 编写；
- 每一种 Attention、量化、采样和调度变体；
- 完整计算机视觉课程；
- 机械可解释性、OCR、语音和扩散模型。

这些内容适合另设进阶专题。

## 参考资料

- [Qwen3.5-9B-Base 模型说明，revision 68c46c4](https://huggingface.co/Qwen/Qwen3.5-9B-Base/blob/68c46c4b3498877f3ef123c856ecfde50c39f404/README.md)
- [Qwen3.5-9B-Base 配置，revision 68c46c4](https://huggingface.co/Qwen/Qwen3.5-9B-Base/blob/68c46c4b3498877f3ef123c856ecfde50c39f404/config.json)
- [Qwen3.5-9B 配置，revision c202236](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json)
- [Qwen3.5-35B-A3B 模型说明，revision 59d61f3](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/59d61f3ce65a6d9863b86d2e96597125219dc754/README.md)
- [Qwen3.5-35B-A3B 配置，revision 59d61f3](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/59d61f3ce65a6d9863b86d2e96597125219dc754/config.json)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088)
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- [Qwen3.8-Flash-Next 技术报告，revision 6988587](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/69885871a64393807d988b27b1b5e380e8f28526/tech_report.pdf)
- [Qwen3.8-Flash-Next 配置，revision de4b8e4](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/config.json)
- [Transformers 参考实现，revision 281dd53](https://github.com/huggingface/transformers/blob/281dd533060988a1de8d063c4c1ea72b304a2bb8/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py)
- [Qwen4-35B-A3B 配置，revision c93e56b](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)
- [Transformers Qwen4 MoE 实现，revision 2b15259](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
