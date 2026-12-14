"""第 13 课：两个 35B-A3B 的权重、MoE 和请求状态。默认读取离线摘录。"""

import argparse
import json
from math import isclose, isqrt
from pathlib import Path
from urllib.request import urlopen

KiB, MiB, GiB = 1024, 1024**2, 1024**3
BF16, FP32, INT64 = 2, 4, 8  # 元素字节数
SNAPSHOT = Path(__file__).parent / "data" / "qwen_35b.json"


def verify_sources(models):
    """只读两个固定版本的 JSON，不下载 .safetensors 分片。"""
    for name, saved in models.items():
        url = f"https://huggingface.co/Qwen/{name}/raw/{saved['revision']}"
        with urlopen(f"{url}/config.json", timeout=20) as response:
            config = json.load(response)["text_config"]
        with urlopen(f"{url}/model.safetensors.index.json", timeout=20) as response:
            index = json.load(response)

        for field, value in saved["text_config"].items():
            if config[field] != value:
                raise ValueError(f"{name}: {field} 与离线摘录不符")
        if config["layer_types"] != saved["layer_pattern"] * 10:
            raise ValueError(f"{name}: 40 层的排列与示例不符")
        if index["metadata"]["total_size"] != saved["total_size"]:
            raise ValueError(f"{name}: 权重字节数与离线摘录不符")
        for layer, kind in enumerate(config["layer_types"]):
            prefix = f"model.language_model.layers.{layer}."
            if prefix + "mlp.gate.weight" not in index["weight_map"]:
                raise ValueError(f"{name}: 第 {layer + 1} 层未找到路由器")
            expected = config["model_type"] == "qwen4_moe_text" and kind == "full_attention"
            has_indexer = prefix + "self_attn.indexer.index_qk_proj.weight" in index["weight_map"]
            if has_indexer != expected:
                raise ValueError(f"{name}: 第 {layer + 1} 层的索引器与示例不符")
        print(f"{name}：已核对配置、每层路由器、QSA 索引器和权重索引")


def moe_counts(c):
    """单层：全部参数和一个 token 使用的参数，都计入路由器和共享门控。"""
    h, experts = c["hidden_size"], c["num_experts"]
    expert = 3 * h * c["moe_intermediate_size"]
    common = h * experts + 3 * h * c["shared_expert_intermediate_size"] + h
    return expert * experts + common, expert * c["num_experts_per_tok"] + common


def ngram_table(c):
    """16 组地址各取一个质数表长，合计后对齐。仅适用于本例的单层 PLE。"""
    assert c["ple_layer_ids"] == [2]
    heads = (c["ngram_size"] - 1) * c["heads_per_ngram"]
    row_width, remainder = divmod(c["ple_embed_dim"], heads)
    assert remainder == 0
    rows = 0
    size = c["ngram_vocab_size_base"]
    for _ in range(heads):
        while any(size % i == 0 for i in range(2, isqrt(size) + 1)):
            size += 1
        rows += size
        size += 1
    alignment = c["make_ngram_vocab_size_divisible_by"]
    padded = rows + (-rows) % alignment
    return rows, padded, padded * row_width * BF16, heads * row_width * BF16


def gr_write_example():
    """固定第 5 课的两维专家输出，演示同一份增量怎样写回四条支路。"""
    y = (0.77 * 2 + 0.4 * 0.5, 0.23 * 3 + 0.4 * 0.5)
    streams = [(2, 4), (6, 2), (1, 1), (3, 0)]
    scales = [1, 0.5, 1.5, 0.25]
    updated = [(a + s * y[0], b + s * y[1]) for (a, b), s in zip(streams, scales)]
    expected = [(3.74, 4.89), (6.87, 2.445), (3.61, 2.335), (3.435, 0.2225)]
    for pair, check in zip(updated, expected):
        assert all(isclose(x, v) for x, v in zip(pair, check))
    print(f"一次 MoE 的输出：[{y[0]:.2f}, {y[1]:.2f}]，写回后：", [(round(a, 4), round(b, 4)) for a, b in updated])


def gdn_bytes(c, gdn_layers):
    """每个请求的 GDN 状态。递归状态按 FP32、卷积状态按 BF16。"""
    assert c["mamba_ssm_dtype"] == "float32"
    k, v = c["linear_key_head_dim"], c["linear_value_head_dim"]
    nk, nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
    recurrent = nv * k * v * FP32
    conv = (2 * nk * k + nv * v) * c["linear_conv_kernel_dim"] * BF16
    return gdn_layers * (recurrent + conv)


def ple_bytes(c):
    history = (c["ple_conv_kernel_size"] - 1) * c["ngram_size"]
    ple_conv = history * c["hc_count"] * c["hidden_size"] * BF16
    ids = (c["ngram_size"] - 1) * INT64
    return ple_conv, ids


def qsa_cost(c, length, layers):
    """一条请求：正式 K/V、完整微块的索引 Key、每层每个 Query 的候选数上限。"""
    if not 1 <= length <= c["max_position_embeddings"]:
        raise ValueError("缓存长度超出本例的范围")
    group = c["indexer_compress_ratio"]
    blocks, tail = divmod(length, group)
    kv = length * layers * 2 * c["num_key_value_heads"] * c["head_dim"] * BF16
    index = blocks * layers * c["indexer_kv_heads"] * c["indexer_head_dim"] * BF16
    candidates = min(blocks, c["indexer_budget"] // group) * group + tail
    return kv, index, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-sources", action="store_true", help="联网核对固定版本的配置和索引")
    args = parser.parse_args()
    models = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    if args.verify_sources:
        verify_sources(models)
    old, new = models["Qwen3.5-35B-A3B"], models["Qwen4-35B-A3B"]
    c = new["text_config"]
    pattern = new["layer_pattern"]
    # Qwen4 的配置类把 full_attention 转成 indexed_attention。
    assert pattern == old["layer_pattern"] == ["linear_attention"] * 3 + ["full_attention"]
    groups, leftover = divmod(c["num_hidden_layers"], len(pattern))
    assert groups == 10 and leftover == 0
    qsa_layers = groups * pattern.count("full_attention")
    gdn_layers = groups * pattern.count("linear_attention")

    gr_write_example()
    total, active = moe_counts(c)
    assert (total, active) == moe_counts(old["text_config"]) == (808_978_432, 28_837_888)
    print(f"每层 MoE：总计 {total:,}，单 token 使用 {active:,}，40 层共保存 {total * c['num_hidden_layers']:,}")
    for name, model in models.items():
        print(f"{name}：{model['total_size']:,} Byte = {model['total_size'] / GiB:.2f} GiB")
    delta = new["total_size"] - old["total_size"]
    rows, padded, table, lookup = ngram_table(c)
    assert (rows, padded, lookup) == (160_003_086, 160_003_584, 4096)
    assert table == 40_960_917_504 and delta == 41_742_868_888
    print(f"相差 {delta / GiB:.2f} GiB，其中 N-gram 表 {table / GiB:.2f} GiB")
    print(f"表长 {rows:,} 行，对齐后 {padded:,} 行，每 token 查表结果 {lookup // KiB} KiB")

    fixed = (gdn_bytes(c, gdn_layers), *ple_bytes(c))
    assert fixed == (int(61.875 * MiB), 144 * KiB, 16)
    print(f"每请求固定状态：GDN {fixed[0] / MiB} MiB，PLE 卷积 {fixed[1] // KiB} KiB，ID {fixed[2]} Byte")
    for length in [2048, 2051, 2052, 4096, 131072, 1048576]:
        kv, index, candidates = qsa_cost(c, length, qsa_layers)
        print(f"{length:>9,} 个位置：K/V {kv / MiB:g} MiB，块 Key {index / MiB:g} MiB，候选 {candidates}")
    before, after = (qsa_cost(c, n, qsa_layers) for n in (2051, 2052))
    assert (before[2], after[2]) == (2051, 2048)
    assert after[0] - before[0] == 20 * KiB

    # 每个 Query 的 QK 和 AV，各按一次乘加 2 FLOPs。只比较注意力主体。
    per_position = 4 * qsa_layers * c["num_attention_heads"] * c["head_dim"]
    for length in (4096, 131072):
        candidates = qsa_cost(c, length, qsa_layers)[2]
        assert candidates == 2048 and per_position * candidates == 335_544_320
        print(f"{length:,} 个位置：全量 {length * per_position / 1e9:.3f} GFLOPs，"
              f"只算候选 {candidates * per_position / 1e9:.3f} GFLOPs")

    # 只算本层路由专家，同一专家在本批里出现多次也只记一份参数。
    top_k = c["num_experts_per_tok"]
    one_expert = 3 * c["hidden_size"] * c["moe_intermediate_size"] * BF16
    for shift, count in [(0, 8), (8, 64)]:
        selected = [range(i * shift, i * shift + top_k) for i in range(8)]
        unique = set().union(*selected)
        assert sum(map(len, selected)) == 64 and len(unique) == count
        assert max(unique) < c["num_experts"] and one_expert == 6 * MiB
        print(f"8 个 token：64 次分配，涉及 {count} 个专家，权重 {count * one_expert // MiB} MiB")

    # 只比较已列张量的总大小，不把它当成进程显存峰值。
    old_c = old["text_config"]
    for key in ("num_hidden_layers", "num_key_value_heads", "head_dim"):
        assert c[key] == old_c[key]
    kv, index, _ = qsa_cost(c, 131072, qsa_layers)
    assert kv == 2560 * MiB and index == 80 * MiB
    old_size = old["total_size"] + kv + gdn_bytes(old_c, gdn_layers)
    new_size = new["total_size"] + kv + index + sum(fixed)
    for label, size, expected_gib in [
        ("Qwen3.5 全部常驻", old_size, 69.53),
        ("Qwen4 全部常驻", new_size, 108.48),
        ("Qwen4 移出 N-gram 表", new_size - table, 70.33),
    ]:
        assert round(size / GiB, 2) == expected_gib
        print(f"{label}：{size / GiB:.2f} GiB，80 GiB 预算余量 {(80 * GiB - size) / GiB:+.2f} GiB")

    for requests, expected_mib in [(1, 321.98), (8, -112.13), (4, 135.94)]:
        length = 1048576 // requests
        kv, index, candidates = qsa_cost(c, length, qsa_layers)
        assert (kv * requests, index * requests, candidates) == (20 * GiB, 640 * MiB, 2048)
        required = requests * (kv + index + sum(fixed))
        margin = 21 * GiB - required
        assert round(margin / MiB, 2) == expected_mib
        print(f"{requests} × {length:,}：状态合计 {required / MiB:.2f} MiB，21 GiB 预算余量 {margin / MiB:+.2f} MiB")


if __name__ == "__main__":
    main()
