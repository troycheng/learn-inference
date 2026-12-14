# 第 11 课：Qwen Sparse Attention 的计算过程

第 3 课中的 Full Attention 让当前位置与所有可见位置计算 QK 分数，再用 Softmax 权重汇总 V。它保留了完整历史，但上下文越长，每个 Query 需要读取和比较的 Key 越多。

Qwen Sparse Attention，简称 QSA，在正式 Attention 前增加一个轻量索引器，先选出候选位置，再对这些位置执行 QK 点积、Softmax 和 V 加权求和。计算步骤与 Full Attention 相同，但参与计算的位置少了，结果不保证与读取全部历史时相同。

索引器负责选位置，核心 Attention 负责计算这些位置对输出的贡献。两者使用各自的投影参数。

## 1. Full Attention 的成本来自哪里

设完整 Prompt 的长度为 `T`。一次不复用前缀的 Prefill 中，分数矩阵的逻辑形状是 `T×T`，因果遮罩排除未来位置。Decode 则只有一个新 Query，它要读取此前缓存和当前位置的 K/V，分数矩阵是一行。沿用第 6 课的记法，这一行的长度是 `T_kv`。

```text
Prefill：T 个 Query × 最多 T 个历史位置
Decode：1 个 Query × T_kv 个可见位置（含当前位置）
```

长上下文中，模型通常不会平均使用所有历史 token。QSA 的目标是用便宜的计算筛出候选位置，再把正式 Attention 的读取范围限制在固定预算内。

## 2. QSA 的两级计算

![QSA 先选择位置，再执行正式 Attention](../assets/11-qsa-two-stage-flow.svg?rev=20261103-1)

两条路径都从隐藏状态开始。索引器用较窄的 Q/K 给连续位置组成的微块打分，把选中的块展开为 token 编号。正式 Attention 根据这些编号读取自己的 K/V，再计算输出。

索引器压缩后的 Key 只用于选择位置，不能代替正式 Attention 的 Key 和 Value。

## 3. 第一步：把历史 Key 压缩成微块

真实 QSA 每 4 个连续 token 组成一个微块。为了手算，先把压缩比例缩小为 `r=2`。假设当前位置能看到 8 个 token：

```text
位置：  1  2 | 3  4 | 5  6 | 7  8
微块：   B0  |  B1  |  B2  |  B3
```

索引器先为每个 token 计算一条轻量 Key，再对同一微块中的 Key 求平均并做 RMSNorm。这里位置从 1 编号，微块 `b` 从 0 编号，`r` 是每块的 token 数：

$$
\overline k_b=\mathrm{RMSNorm}\left(\frac{1}{r}\sum_{j=0}^{r-1}k_{br+j+1}\right)
$$

例如：

```text
k3 = [1, 3]
k4 = [3, 1]
```

代入 `b=1、r=2`，取到的就是 `k3、k4`。先只计算平均值：

$$
\frac{[1,3]+[3,1]}{2}=[2,2]
$$

平均结果还要经过 RMSNorm。若暂时忽略 epsilon、学习缩放取 1，均方根为 2，归一化结果就是 `[1,1]`。后面的索引分数和正式 Attention 分数作为已知输入给出，用于演示选块和汇总，并非由这一对 Key 推导得到。

本次打分使用四条微块 Key，原始的八条索引 Key 仍保存在请求缓存中。真实配置 `r=4`，索引器比较的 Key 数量约为可见位置数的四分之一；状态保存方式见第 9 节。

### 3.1 为什么先平均，再加入 RoPE

RoPE 会让不同位置的同一组特征旋转不同角度。如果先给每个 token 加 RoPE，再把四个不同角度的向量平均，内容和位置信息会混在一起。

QSA 采用下面的顺序：

```text
原始索引器 Key
→ 微块内 AvgPool
→ RMSNorm
→ 给整个微块设置一个位置
→ Partial RoPE
```

微块使用起始 token 的位置。Query 仍使用当前 token 自己的位置。

## 4. 第二步：Query 为每个微块打分

索引器有多个 Query 头和一个共享 Key 头。Query 经 RMSNorm 和 Partial RoPE 后，与完成前节变换的微块 Key 点积；负数经过 ReLU 变成 0，再把各头分数相加。下式中的 Q/K 均指这些变换后的向量：

$$
I_{i,b}=\frac{1}{\sqrt{D_{idx}}}\sum_h\mathrm{ReLU}\left(q_i^{(h)}\cdot\overline k_b\right)
$$

`D_idx` 是索引器头维度，真实配置为 128。`I[i,b]` 表示位置 `i` 对微块 `b` 的重要性估计。它不是正式 Attention Score，也不进入最终的 Softmax。

继续使用 8 个位置的例子。假设当前位置的索引器为四个微块得到：

```text
微块          B0    B1    B2    B3
索引器分数    0.2   1.7   0.6   1.1
```

如果 token 预算为 4、每块 2 个 token，那么最多选择两个完整微块。Top-2 结果为：

```text
B1、B3
```

展开成原始 token 位置：

```text
B1 → 位置 3、4
B3 → 位置 7、8

正式 Attention 的候选位置：3、4、7、8
```

微块只减少了索引器的比较次数。选中后仍会回到原始 token 位置。

## 5. 因果关系怎样作用于微块

位置 `i` 只能给已经完整出现的微块打分。若一个微块包含位置 9～12，而当前只处理到位置 10，这个微块还不能作为完整微块参与 Top-K。

最后一个不完整微块中的可见 token 会直接加入候选集合：

```text
完整微块：参与索引器打分和 Top-K
末尾未满 4 个 token：直接保留
未来 token：因果遮罩禁止读取
```

这样既不会泄露未来位置，也不会因为等待凑满四个 token 而丢掉最近上下文。

Prefill 时，每一行 Query 能看到的完整微块数不同；Decode 时，当前 Query 可以给此前所有完整微块打分，再把末尾不足四个的历史 token 加进候选集合。

`K=2048` 是完整微块展开后的 token 预算。末尾还有 0～3 个可见位置时，它们另行加入，所以正式 Attention 最多读取 `2048+3=2051` 个位置。比如可见长度为 2051：前 2048 个位置组成 512 个完整微块，末尾 3 个位置直接保留。本课把当前位置也计入可见长度。

## 6. 第三步：对选中的原始 K/V 做正式 Attention

索引器已经选出位置 3、4、7、8。接下来使用正式 Attention 的 Q/K/V，为这四个位置重新计算分数。

假设缩放和因果遮罩后的正式 Attention Score 为：

```text
位置          3     4      7     8
Score        0.4   1.2   -0.3   0.7
```

Softmax 权重约为：

```text
位置           3        4        7        8
权重        0.19716  0.43879  0.09791  0.26614
```

四个位置的 Value 为：

```text
V3 = [1,0]
V4 = [0,2]
V7 = [1,1]
V8 = [2,0]
```

输出为：

$$
\begin{aligned}
o\approx{}&0.19716[1,0]+0.43879[0,2]\\
&+0.09791[1,1]+0.26614[2,0]\\
\approx{}&[0.827,0.975]
\end{aligned}
$$

权重显示五位小数，最终输出取三位小数。这一步与第 3 课相同，变化只在于 Softmax 的输入从八个可见位置缩小到四个候选位置。

## 7. 为什么不能直接使用索引器分数

索引器追求低成本，所以它的头数、宽度和 Key 数量都比正式 Attention 小。它只要大致找对相关位置，不需要生成最终上下文向量。

两套分数承担不同职责：

| 分数 | 比较对象 | 作用 | 是否进入 V 加权求和 |
| --- | --- | --- | --- |
| 索引器分数 | Query 与压缩微块 Key | 选择候选位置 | 否 |
| Attention Score | 正式 Query 与原始 token Key | 计算 Softmax 权重 | 是 |

如果直接用索引器分数汇总 V，微块中的多个 token 只能共享一个粗粒度分数，正式 Q/K 投影也失去作用。QSA 因而是一套“粗选加精算”的两级结构。

## 8. 回到 Qwen3.8-Flash-Next 的真实配置

QSA 层的核心 Attention 仍是带输出门控的 GQA：

```text
Hidden Size                 2560
Query Heads                 24
KV Heads                    2
Head Dimension              256
```

轻量索引器使用：

```text
Indexer Query Heads         4
Indexer Shared Key Heads    1
Indexer Head Dimension      128
Compression Ratio r         4 token / 微块
Token Budget K              2048
Block Budget                2048 / 4 = 512 个完整微块
```

正式 Attention 和索引器都使用 Partial RoPE。正式头的 256 维中有 64 维参与 RoPE；索引器头的 128 维中同样有 64 维参与 RoPE。

模型共有 12 个 QSA 层，每隔三个 Gated DeltaNet 层出现一次。QSA 负责从原始长上下文中重新取回具体 token 信息，Gated DeltaNet 则用固定大小状态连续汇总历史。

## 9. QSA 保存哪些请求状态

一个微块这次没被选中，下一个 Query 仍可能选中它。所以 QSA 要为每个位置保留正式 K/V。索引器还有自己的缓存：可以保留每个位置的索引 Key，也可以直接存合成后的微块 Key。

每 4 个位置组成一个微块。假设前 8 个位置已经算完，现在追加第 9 个位置：

| Transformers 参考实现 | 前 8 个位置留下的索引数据 | 第 9 个位置如何使用它们 |
| --- | --- | --- |
| [Qwen3.8-Flash-Next，281dd53](https://github.com/huggingface/transformers/blob/281dd533060988a1de8d063c4c1ea72b304a2bb8/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L654-L702) | 8 条逐位置的原始索引 Key | 把前 4 条和后 4 条分别合成微块 Key，再给两个微块打分 |
| [Qwen4-35B-A3B，2b15259](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1334-L1358) | 2 条已经合成的微块 Key | 直接给这两个微块打分，保留第 9 个位置的数据，等后续位置凑成一块 |

完整微块里的四个位置已经确定，微块 Key 可以复用。每个新 Query 都要重新打分，选出的块可以不同。第 9 个位置还没凑成一块，照样参加本次正式 Attention。

两种实现的缓存大小也不同。若每层有 131,072 个位置，每条索引 Key 为 128 维、按 BF16 保存，前者需要 32 MiB 原始索引 Key，后者的完整微块 Key 只需 8 MiB。这个差别只涉及索引器。[第 13 课](13-qwen4-inference.md)会把正式 K/V 和其他请求状态一起算进去。

## 10. Prefill 与 Decode 中的成本

设压缩比例为 `r`、完整微块展开后的 token 预算为 `K`。本节固定头数和头维度，只比较序列长度带来的运算增长。

完整 Prompt 长度为 `T` 时，Prefill 的索引器仍要让各个 Query 与其可见微块比较，总打分计算量约为：

$$
O\left(\frac{T^2}{r}\right)
$$

核心稀疏 Attention 每个 Query 最多处理 `K+r−1` 个位置，包含末尾不足一块的 token。在固定 `r` 下，其计算量记为：

$$
O(TK)
$$

Decode 中只有一个新 Query：

```text
索引器：与约 T_kv/r 个微块比较
核心 Attention：读取最多 K+r−1 个候选位置的 K/V
```

### 10.1 131072 个可见位置的数据规模

沿用 Qwen3.8-Flash-Next 的参考实现，只看一个 QSA 层、一个 Decode Query，设 `T_kv=131072`，包含当前位置。下面统一按 BF16、每元素 2 Byte 计算张量的逻辑有效载荷，不把它直接当作 HBM 实测流量。

正式 GQA 有 2 个 K/V 头，每头 256 维。一个历史位置的 K/V 共占：

$$
2\times2\times256\times2\ \text{Byte}=2048\ \text{Byte}
$$

这个长度恰好能被 4 整除，没有不足一块的尾部位置：

| 阶段及其数据 | 位置或条目数 | BF16 逻辑有效载荷 |
| --- | ---: | ---: |
| 稠密 GQA 读取全部历史 K/V | 131,072 个位置 | 256 MiB |
| QSA 索引器求微块平均：原始索引 Key | 131,072 条，每条 128 维 | 32 MiB |
| QSA 索引器打分：压缩后的微块 Key | 32,768 条，每条 128 维 | 8 MiB |
| QSA 核心 Attention：选中位置的 K/V | 2,048 个位置 | 4 MiB |

一条索引 Key 是 `128×2=256 Byte`。因此原始索引 Key 为 `131072×256=32 MiB`；四条合成一条后，微块 Key 为 `32768×256=8 MiB`。

课程引用的 [Transformers 参考实现](https://github.com/huggingface/transformers/blob/281dd533060988a1de8d063c4c1ea72b304a2bb8/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L654-L702) 每次从原始索引 Key 计算微块平均，再打分选块。因此分析这份实现时，不能只计算 8 MiB 微块 Key 和 4 MiB 候选 K/V，漏掉前面的 32 MiB 原始索引 Key。

这几个数不能直接相加作为 HBM 流量。中间张量可能被缓存或融合，参考实现还包含 FP32 转换和临时结果；正式 Attention 是否真正只读取候选 K/V，也取决于稀疏内核。

在这版 Qwen3.8 实现中，完整 K/V 和原始索引 Key 仍需保存。表中的 256 MiB 与 4 MiB 对比的是全部位置和候选位置的 K/V 大小，不能据此推算总缓存压缩比或端到端加速倍数。[复算程序](../../examples/qsa_walkthrough.py)检查了这些字节数、微块编号和尾部候选上限。

上下文越长，固定候选预算相对完整历史越小，但总收益还取决于索引器和稀疏内核的成本。技术报告中的 1M 上下文实验显示，QSA 相比稠密 GQA 的 Attention 模块内核，Prefill 加速 7.6 倍，Decode 加速 4.9 倍。该结果包含索引器和稀疏核心 Attention，但不包含 MoE、Gated DeltaNet、调度、通信和其他端到端时间。

稀疏结构本身不保证加速。Kernel 必须根据候选位置只读取并计算选中的 K/V；如果只是给完整 `T×T` 分数矩阵加一层遮罩，矩阵乘法仍然是稠密的。Transformers 参考实现主要用于表达模型语义，报告中的性能来自专用的融合 QSA Kernel。

## 11. QSA 与 MTP 的关系

模型的 MTP 模块也使用 QSA。推测解码的多个预测步骤处理相近的上下文，技术报告中的推理方案让后续 MTP 步骤复用第一次选择的 Top-K 位置，省去重复索引。

这里复用的是“候选位置编号”，不是复用正式 Attention 输出。每个预测步骤仍要用自己的 Query 对选中的 K/V 执行核心 Attention。

## 12. 理解检查

1. QSA 的索引器和核心 Attention 分别使用哪套 Q/K？
2. 微块平均后的 Key 能否直接替代正式 Attention 的 Key？
3. `r=4`、`K=2048` 时，最多选择多少个完整微块？加上尾部后最多读取多少个位置？
4. 当前 Query 只能看到最后一个微块中的两个 token，这两个 token 会怎样处理？
5. QSA 为什么不能把 KV Cache 直接缩小到 2048 个位置？
6. 报告中的 Attention Kernel 加速能否直接当作端到端服务加速？
7. 对本课的 Qwen3.8 参考实现，`T_kv=131072` 时，为什么不能把 8 MiB 微块 Key 与 4 MiB 候选 K/V 的和当成索引器和 Attention 的实测 HBM 流量？
8. 固定正式 Attention 的 Q/K/V 和候选位置集合，只改变索引器分数的数值，但没有改变 Top-K 结果，正式 Attention 输出会改变吗？

<details>
<summary>参考答案</summary>

1. 索引器使用独立的轻量 Q/K；核心 Attention 使用正式 Q/K/V。
2. 不能。压缩 Key 只用于估计微块重要性；选中后仍要读取原始 token 的正式 K/V。
3. 最多 512 个完整微块，展开为 2048 个位置；再加最多 3 个尾部位置，上限为 2051。可见长度能被 4 整除时，没有额外尾部。
4. 它们属于末尾不完整微块，不参加完整微块 Top-K，但会直接加入候选集合。
5. 每个 Query 可能选择不同位置，完整历史 K/V 仍需保留；2048 是完整微块展开后的 token 预算，不是 Cache 的保存上限。
6. 不能。端到端时间还包含其他模型层、通信、调度、采样和服务开销。
7. 参考实现还要从 32 MiB 原始索引 Key 计算微块平均；各阶段的逻辑张量大小不等于 HBM 流量，缓存、融合、精度转换和实际 Attention 内核都会影响读写次数。
8. 不会。索引器向正式 Attention 提供的是候选位置编号，分数本身不参与最终 Softmax。候选位置及正式 Q/K/V 都没变，数学输出就不变。

</details>

## 13. 资料来源

- [Qwen3.8-Flash-Next 技术报告，revision 6988587](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/69885871a64393807d988b27b1b5e380e8f28526/tech_report.pdf)
- [Qwen3.8-Flash-Next 配置，revision de4b8e4](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/config.json)
- [Transformers 参考实现，revision 281dd53](https://github.com/huggingface/transformers/blob/281dd533060988a1de8d063c4c1ea72b304a2bb8/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py)

---

[上一课：Gated Residual 与 Decoder Layer 数据流](10-gated-residual.md) · [返回课程路线](../roadmap.md) · [下一课：N-gram Embedding 与推理状态](12-ngram-embedding.md)
