# 第 13 课：Qwen4-35B-A3B 的模型结构与推理开销

一台服务器已经能运行 Qwen3.5-35B-A3B。换成 Qwen4-35B-A3B，原来的显存预算还够吗？

两个模型的文本 Decoder 都有 40 层，每层从 256 个专家中选 8 个，另有 1 个共享专家。专家的数量和大小都一样，官方权重索引列出的张量大小却相差近 39 GiB：

| 完整检查点 | 索引中的 `metadata.total_size`（Byte） | 换算为 GiB |
| --- | ---: | ---: |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/59d61f3ce65a6d9863b86d2e96597125219dc754/model.safetensors.index.json) | 71,903,655,008 | 66.97 |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json) | 113,646,523,896 | 105.84 |

索引统计所有分片中张量的总字节数。假设单卡有 80 GiB 可用，Qwen4 的完整检查点已经超出预算。多出来的参数在哪一层？每生成一个 token 都要读完这些参数吗？

## 1. 40 层 Decoder 的排列

沿用[第 12 课](12-ngram-embedding.md)的示意输入，最近三个 token 是“大 / 模型 / 推理”，对应示例 ID `2、5、7`。这组切分和编号只用于讲解。假设前两个位置已经算完，现在输入“推理”，用它的输出预测下一个 token。

![Qwen4 的 40 层分为 10 组，每组前三层用 GDN，第四层用 QSA，每层都有 MoE。只有第 2 层额外接收词组向量。](../assets/13-qwen4-decoder.svg)

图中层号从 1 开始。每组的前 3 层用 Gated DeltaNet（GDN）更新各自的递归状态，第 4 层用 Qwen Sparse Attention（QSA）从可见位置中选择候选。两种层的后半段都执行 MoE。这样排 10 组，共有 30 个 GDN 层、10 个 QSA 层和 40 个 MoE 子层。

第 10～12 课以 Qwen3.8-Flash-Next 为例。Qwen4 沿用了四支路、QSA 和 N-gram 查表，但层数、支路宽度和专家数变了。对照三个检查点的 `text_config` 可以看出：

| 配置 | [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/59d61f3ce65a6d9863b86d2e96597125219dc754/config.json) | [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/config.json) | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) |
| --- | ---: | ---: | ---: |
| GDN 层数 | 30 | 36 | 30 |
| 每组第 4 层的注意力 | Full Attention | QSA | QSA |
| 层间支路数 × 每条宽度 | 1 × 2048 | 4 × 2560 | 4 × 2048 |
| 路由专家 | 256 选 8 | 512 选 10 | 256 选 8 |
| 每个 token 的 N-gram 查表结果（BF16） | 无 | 5 KiB | 4 KiB |

有一处看配置时容易误读。[Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/59d61f3ce65a6d9863b86d2e96597125219dc754/config.json) 和 [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) 的 `layer_types` 里，每隔三层都写着 `full_attention`。在 Qwen4 中，[Transformers 加载配置时](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py#L191-L201)会把它转换成 `indexed_attention`。再查[第 4 层的权重](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json)，能找到 `layers.3.self_attn.indexer.index_qk_proj.weight`。这里的 `3` 是从 0 开始的数组下标。这层多了一组给索引器算 Q、K 的参数。

## 2. 一个 token 经过前四层

### 2.1 从 Token ID 到四条残差支路

用 ID `7` 查普通 Token Embedding 表，取出一行 2048 个数。模型[把这一行复制成四份](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1659-L1675)，记作 `R1、R2、R3、R4`。四条支路起初完全相同。进入第 1 层后，门控残差（GR）从中读出一条 2048 维向量，交给 GDN。GDN 结合前两个位置留下的状态算出更新量，再由 GR 按各支路的系数分别加回去。从这一步起，四条支路的数值就可能不同了。

第 1 层的 MoE 读的是**刚由 GDN 更新过的四条支路**。它有自己的一组读写门控。MoE 写回之后，四条支路才一起进入第 2 层。

### 2.2 第 2 层的两份输入

第 2 层用到两份输入。其中一份必须等第 1 层算完，另一份只要知道最近三个 ID 就可以准备。

| 输入 | “推理”这个位置用到的数据 | 用途 |
| --- | --- | --- |
| 第 1 层的输出 | 四条 2048 维向量 | 保留上层的计算结果，决定各支路需要多少词组信息 |
| N-gram 查表结果 | `[5,7]` 和 `[2,5,7]` 各查 8 行，每行 128 维 | 拼成一条 2048 维词组向量 |

[逐层嵌入模块（PLE）](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L974-L987)根据两份输入计算门控，结合局部因果卷积，把更新量加到四条支路上。随后第 2 层照常执行 GDN 和 MoE。配置中的 `ple_layer_ids=[2]` 指整个模型的第 2 层，后面九组不会再查一次这张表。

第 3 层仍用 GDN。到了第 4 层，QSA 为当前位置计算 Query，索引器决定哪些位置可以参加正式 Attention。此时总共只有 3 个位置，连一个 4 token 的微块都没凑满，三个位置全部保留。这个例子里，QSA 没省掉任何位置的点积。

## 3. 四条支路共用一次专家路由

第 4 层的 QSA 写回后，“推理”这个位置仍有四条向量。路由器用哪一条来选专家？[Decoder 先通过 GR](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1563-L1571)读出一个混合向量 `x`，再把它交给 MoE。路由器只给这个 `x` 选一次专家。

![四条支路经 GR Read 混合成 x，路由专家和共享专家共同算出 y，四条支路分别把 y 乘以各自的系数后加回原输入。](../assets/13-gr-moe.svg)

图里有三组容易混淆的数：

| 系数 | 一个 token 有几个 | 乘在什么上面 |
| --- | ---: | --- |
| 路由权重 | 8 个，合计为 1 | 各自选中的路由专家输出 |
| 共享门控 | 1 个 | 共享专家输出 |
| GR 写入系数 | 4 个 | 同一份 MoE 输出，分别写入四条支路 |

[路由器](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L703-L743)用 `x` 给 256 个专家打分，做 Softmax、取 Top-8，再把选中的权重归一化。共享专家也读 `x`，它的门控单独用 Sigmoid 计算。两路相加，得到同一个更新量 `y`。四个写入系数在 MoE 计算前就已由[原支路的归一化结果](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1508-L1518)算好。

沿用[第 5 课](05-dense-and-moe.md)的二维手算。为了只看写回这一步，直接使用当时的 Top-2 路由结果和共享分支结果：

```text
路由专家合计    0.77 × [2,0] + 0.23 × [0,3] = [1.54,0.69]
共享专家贡献    0.4 × [0.5,0.5]              = [0.20,0.20]
MoE 输出 y                                   = [1.74,0.89]
```

给定四条支路进入 MoE 前的原值和写入系数，每条支路只做一次 `原值 + 系数 × y`。例如第 2 条支路得到 `[6,2] + 0.5 × [1.74,0.89] = [6.87,2.445]`。

| 支路 | 原值 | 写入系数 | 写回后 |
| --- | --- | ---: | --- |
| R1 | `[2,4]` | 1 | `[3.74,4.89]` |
| R2 | `[6,2]` | 0.5 | `[6.87,2.445]` |
| R3 | `[1,1]` | 1.5 | `[3.61,2.335]` |
| R4 | `[3,0]` | 0.25 | `[3.435,0.2225]` |

回到实际模型。若本轮有 `B` 条等长请求，每条处理 `T_q` 个新位置，层间传递的是 `[B,T_q,4,2048]`，实现中最后两轴展平为 8192。MoE 只收到 `[B,T_q,2048]`。因此每层有 `B × T_q` 次路由决策，每次选 8 个专家。批量执行时，路由器可以用一次矩阵乘法同时算完这些分数。

第 4 层写回后，第 5～40 层继续按每四层一组的顺序计算，每层有自己的参数和请求状态。最后一次 GR 读取把四条支路合成一条 2048 维向量，[LM Head](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L2541-L2543)再给词表中的 248,320 个候选打分。采样或贪心选择发生在这之后。

把“推理”经过的几次选择放在一起，就能分清它们各自依赖什么：

| 操作 | 根据什么选 | 选出什么 |
| --- | --- | --- |
| 第 2 层的 N-gram 查表 | 最近两三个 Token ID | 16 个参数表行号 |
| 第 4 层的 QSA 索引 | 当前 Query 与各完整微块 Key 的匹配分数 | 当前可用的历史位置，另保留未满一块的尾部 |
| 每层的 MoE 路由 | 这层 GR 读出的 `x` | 8 个路由专家及其权重 |

## 4. 两个 35B-A3B 的权重差额

### 4.1 两代模型的专家一样大

[第 8 课](08-config-and-sizing.md)按照 SwiGLU 的三个投影算过专家参数。两个模型的输入宽度都是 2048，中间宽度都是 512。每个专家有 `3 × 2048 × 512 = 3,145,728` 个参数。按 BF16 存储，恰好是 6 MiB。

路由器另外需要 `2048 × 256` 个参数，共享门控需要 2048 个。把两项一起计入：

| 统计范围 | 专家数 | 每层 MoE 参数量 |
| --- | ---: | ---: |
| 模型保存的全部专家 | 256 + 1 | `257 × 3,145,728 + 2048 × 257 = 808,978,432` |
| 一个 token 用到的专家 | 8 + 1 | `9 × 3,145,728 + 2048 × 257 = 28,837,888` |

两者的 40 层 MoE 都保存了约 32.36B 参数，单个 token 在这 40 个 MoE 子层中用到约 1.15B。模型名中的 A3B 还包括注意力等其他模块用到的参数。

### 4.2 一张约 38 GiB 的表，每次查出 4 KiB

[Qwen4 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md#model-overview)把约 20B 的 N-gram Embedding 和约 2B 的多 token 预测模块（MTP）单独列在 35B 之外。检查点里还包括视觉编码器。纯文本、不开 MTP 的前向计算用不到所有这些模块，权重索引却会把它们全部算进去。

回到第 2 层的 16 次查表。每组地址对应约 1,000 万行，每行 128 个 BF16 数。模型需要保存所有能查到的行，这个位置只取其中 16 行：

| 统计范围 | 计算 | 大小 |
| --- | --- | ---: |
| 整张参数表 | 16 × 10,000,000 行 × 128 × 2 Byte | 约 38.15 GiB |
| 一个 token 查出的向量 | 16 × 1 行 × 128 × 2 Byte | 4 KiB |

按两个索引的原始字节数相减，差额是 38.88 GiB。扣掉 N-gram 表后，其余部分合计相差约 0.73 GiB。两代模型都有 MTP，不能再把 Qwen4 的整套 MTP 都算作新增权重。

<details>
<summary>复算细节：为什么实际行数略大于 1.6 亿？</summary>

[建表代码](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L792-L824)从 10,000,000 开始取 16 个依次增大的质数作为各组表长，合计 160,003,086 行，按 512 行对齐到 160,003,584 行。按 BF16 计算是 40,960,917,504 Byte。复算程序使用对齐后的行数。

</details>

若这张 BF16 表原本全部驻留在单卡上，移到主机内存可以腾出约 38 GiB。因为查表只依赖 Token ID，GPU 算第 1 层时就可以预取第 2 层要用的行。若传输赶不上计算，第 2 层仍然要等。4 KiB 只说明传多少数据，回答不了要等多久。

## 5. 一条请求需要保存多少状态

把“大 / 模型 / 推理”放到一段长文末尾。对当前的“推理”，N-gram 仍然只用最近三个 ID，但 QSA 可以选中很久以前的段落。下一步换了 Query，可能就要用到这一步没选中的段落。因此，模型要为每个位置保留正式 K/V。

以下按单条纯文本请求、整个模型合计，不启用 MTP、前缀共享或多卡复制。`T_kv` 是写入本轮 K/V 之后的总位置数。先算随长度增长的部分，再算每条请求各自保留的状态。

### 5.1 正式 K/V 和索引器 Key

一个位置在一层 QSA 里有 2 个 KV 头，每个头的 K、V 各有 256 个 BF16 数。10 层合计：

```text
每位置正式 K/V = 10 层 × 2 个头 × 2 份向量 × 256 × 2 Byte = 20 KiB
```

索引器还需要自己的 Key。按本课引用的 [Qwen4 实现](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1334-L1358)，每 4 个位置合成一条微块 Key，每条 128 维，只有 1 个索引 KV 头。以 BF16 计，一个完整微块在 10 层共占 `10 × 128 × 2 = 2560 Byte`，平均每个位置 640 Byte。

| `T_kv` | 每层完整微块数 | 10 层正式 K/V | 10 层微块 Key | 当前 Query 每层最多选中的位置数 |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1,024 | 80 MiB | 2.5 MiB | 2,048 |
| 131,072 | 32,768 | 2.5 GiB | 80 MiB | 2,048 |
| 1,048,576 | 262,144 | 20 GiB | 640 MiB | 2,048 |

这三种长度都能被 4 整除。若末尾还剩 1～3 个位置，它们另计；[第 11 课](11-qwen-sparse-attention.md)解释了为什么最多有 2,051 个候选。表中只算完整微块的有效数据，不含尾部暂存和运行时预留空间。

### 5.2 GDN 和 PLE 的固定状态

GDN 每处理一个位置，都把结果更新到原有的状态矩阵里。每个 V 头保存一张 `128 × 128` 的矩阵，32 个头按 FP32 保存，每层 2 MiB，30 层共 60 MiB。

卷积还要保留最近几步的输入。GDN 的 Q、K 各有 `16 × 128` 个数，V 有 `32 × 128` 个数，拼起来是 8192 个通道。按[本例的缓存布局](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/cache_utils.py#L1442-L1456)，每个通道给 4 个位置留空间。PLE 则用间隔为 3 的四点卷积，最早用到前面第 9 个位置，所以要保留 9 步。

| 每条请求各存一份 | 计算 | 容量 |
| --- | --- | ---: |
| GDN 递归状态 | 30 × 32 × 128 × 128 × 4 Byte | 60 MiB |
| GDN 卷积状态 | 30 × 8192 × 4 × 2 Byte | 1.875 MiB |
| PLE 卷积历史 | 1 × 4 条支路 × 2048 × 9 × 2 Byte | 144 KiB |
| 下次查表所需的 ID | 最近 2 个 ID，按 int64 保存 | 16 Byte |

合计约 62.02 MiB。这里的两个 8192 含义不同：GDN 的 8192 是 Q、K、V 拼接后的通道数，PLE 的 `4 × 2048` 来自四条残差支路。GR 本身不需要为过去每个位置永久保留四条支路。

## 6. 上下文长度和批大小对单步开销的影响

### 6.1 上下文变长，索引器仍要比较更多微块

只看一次 Decode 中一个新位置的 QK 点积和 V 加权求和。对一个 Query 头、一个候选位置，两个运算各有 256 次乘加。每次乘加按 2 FLOPs 计。10 层、每层 16 个 Query 头，每多算一个位置合计增加 `10 × 16 × 2 × 256 × 2 = 163,840 FLOPs`。

| 可见位置数 | 全量计算 QK 和 V 加权和 | 仅计算选中的 2,048 个位置 | 索引器每层需比较的微块数 |
| ---: | ---: | ---: | ---: |
| 4,096 | 0.671 GFLOPs | 0.336 GFLOPs | 1,024 |
| 131,072 | 21.475 GFLOPs | 0.336 GFLOPs | 32,768 |

在第二行，正式 Attention 参与计算的位置少了 63/64。索引器仍需打分和选块，其他子层也要照常运行。[这版参考代码](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1450-L1478)用候选编号构造遮罩。若内核仍对完整矩阵做乘法，连表中的算术节省也未必实现。判断实际收益时，要分别看索引器、正式 Attention 和整步 Decode 的耗时。

### 6.2 批量处理时，哪些专家权重可以复用

现在让 8 条请求各解码一个 token。每层共分配 `8 × 8 = 64` 次路由专家任务。假设只看这一层的路由专家，把两种极端情况放在一起：

| 8 个 token 的路由结果 | 不同专家数 | 涉及的不同专家权重（BF16） |
| --- | ---: | ---: |
| 全都选中同一组专家 | 8 | 8 × 6 MiB = 48 MiB |
| 每个 token 选的专家完全不同 | 64 | 64 × 6 MiB = 384 MiB |

第一种情况下，每个选中的专家能把 8 个输入排成一个矩阵，一起乘同一套权重。第二种情况下，每个专家只收到一行。两批的专家分配次数相同，权重复用机会却不同。表里每套权重只算一次，实际从显存读几次取决于内核和缓存。使用专家并行时，还要检查这些任务是否集中到了少数几张卡上。

## 7. 部署评估：权重放置与并发容量

### 7.1 单卡 80 GiB 的权重放置方案

回到开头的换模型问题。只考虑一条已缓存 131,072 个位置的请求。假设所有检查点张量均按原精度加载，只有第三种方案把 N-gram 表放在主机上。三种方案都不执行 MTP，暂不计临时激活、通信缓冲区和内存分配开销。

| 单卡方案 | GPU 上的检查点张量 | 正式 K/V | 微块 Key | 固定状态 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 全部常驻 | 66.97 GiB | 2.5 GiB | 无 | 61.875 MiB | 69.53 GiB |
| Qwen4 全部常驻 | 105.84 GiB | 2.5 GiB | 80 MiB | 62.02 MiB | 108.48 GiB |
| Qwen4 仅移出 N-gram 表 | 67.69 GiB | 2.5 GiB | 80 MiB | 62.02 MiB | 70.33 GiB |

两个模型都有 10 层需要正式 K/V，KV 头数和头维度也相同，所以这一列没变。Qwen4 全部常驻的方案可以排除。若运行时支持单独移出 N-gram 表，第三种方案还剩约 9.67 GiB。下一步要测长输入 Prefill 的显存峰值，以及第 2 层等待预取的时间。

### 7.2 同样多的缓存位置，分给几条请求

再看另一台运行 Qwen4 的服务器。扣掉权重、运行时和临时计算占用后，单卡有 **21 GiB 专供请求状态使用**。比较两组缓存快照，所有请求相互独立，不共享前缀：

- A：1 条请求，已缓存 1,048,576 个位置。
- B：8 条请求，每条已缓存 131,072 个位置。

两边都存了 1,048,576 个位置。正式 K/V 共 20 GiB，微块 Key 共 640 MiB。换算成 MiB 后，留给固定状态的空间都是 `21 × 1024 − 20 × 1024 − 640 = 384 MiB`。

| 快照 | 固定状态 | 全部已列状态 | 与 21 GiB 预算相比 |
| --- | ---: | ---: | ---: |
| A：1 条长请求 | 62.02 MiB | 21,182.02 MiB | 余 321.98 MiB |
| B：8 条短请求 | 496.13 MiB | 21,616.13 MiB | 缺 112.13 MiB |

表中先按字节相加，再保留两位小数。B 光是 8 份 GDN 递归矩阵就需要 480 MiB，已经超过剩余的 384 MiB。即使暂时忽略卷积状态，也可以排除这个方案。

A 的已列数据能放下，但还没计入实际缓存分块、对齐和分配器预留。它也已经达到模型配置的最大位置数，只适合比较容量，不能拿来承诺继续生成的空间。上线前应按目标输入和最大输出长度重算，再用真实请求回放，检查峰值显存和逐 token 延迟。

## 8. 案例复盘

1. 第 4 层收到 `[8,1,8192]` 的层间张量。8 条请求各处理一个位置。Router 的分数矩阵多大？一共会选出多少个路由专家编号？
2. 一条请求从 2,051 个可见位置增到 2,052 个。正式 K/V 增加了多少？当前 Query 的候选上限为何反而减少？
3. 假设只把 N-gram 表移到主机，其他参数和缓存布局不变。哪个量会下降：检查点大小、GPU 常驻权重、每请求正式 K/V？怎样确认查表是否拖慢了推理？
4. 保持已经缓存的总位置数不变，改为 4 条各 262,144 个位置的请求。按第 7 节的假设，21 GiB 还剩多少？

<details>
<summary>参考答案</summary>

1. GR 读出 `[8,1,2048]`。展平后路由器算出 `[8,256]` 的分数，选出 `8 × 8 = 64` 个编号，允许不同请求选中同一个专家。共享专家不占这 64 个名额。
2. 10 层正式 K/V 增加 20 KiB。原来有 512 个完整微块和 3 个尾部位置，最多用 2,051 个位置。新增一个位置后凑成 513 个完整块，只能选 512 个，尾部清空，候选上限回到 2,048。
3. 下降的是 GPU 常驻权重。固定请求、批大小和模型精度，对比两种放置方式下第 2 层等待查表结果的时间、首 token 延迟和后续 token 间隔。查表与第 1 层计算重叠的部分，不应重复算作等待。
4. 总位置数仍为 1,048,576，且各请求长度都能被 4 整除。固定状态共约 248.06 MiB，预算还剩约 135.94 MiB，未计运行时额外开销。

</details>

在仓库根目录运行 [第 13 课复算程序](../../examples/qwen4_walkthrough.py)：

```bash
python3 examples/qwen4_walkthrough.py
```

默认读取[固定版本的配置和索引摘录](../../examples/data/qwen_35b.json)。加上 `--verify-sources` 可直接与两份官方配置和权重索引比对。两种方式都不下载权重分片。

## 9. 资料来源

- Qwen4-35B-A3B：[模型说明](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md)、[配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)、[权重索引](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json)。
- Qwen3.5-35B-A3B：[配置](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/59d61f3ce65a6d9863b86d2e96597125219dc754/config.json)、[权重索引](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/59d61f3ce65a6d9863b86d2e96597125219dc754/model.safetensors.index.json)。
- Transformers：[GDN 的递归状态](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L400-L445)、[卷积通道](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L463-L484)、[N-gram 历史 ID](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L854-L880)、[PLE 卷积](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L918-L965)、[微块缓存与尾部](https://github.com/huggingface/transformers/blob/2b15259ebc1d85032c9b0e8b80a18e71e7199dcc/src/transformers/cache_utils.py#L355-L407)。

---

[上一课：N-gram Embedding 与推理状态](12-ngram-embedding.md) · [返回课程路线](../roadmap.md)
