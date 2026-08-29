import os
from collections.abc import Mapping


def _read_corpus_as_byte_tuples(
    input_path: str | os.PathLike,
    special_tokens: list[str],
) -> dict[tuple[bytes, ...], int]:
    """
    读取整个语料为一个 bytes 序列，并去掉其中的 special_tokens。
    返回格式：{(token1, token2, ...): count}，这里只有一个 key，count=1。
    """
    with open(input_path, "rb") as f:
        data = f.read()

    # 把语料里的 special_tokens 整段替换掉，避免它们参与 BPE 训练
    for tok in special_tokens:
        b = tok.encode("utf-8")
        if b:
            # 用空格代替整段 special token，确保不会出现 b"<|" 这样的片段
            data = data.replace(b, b" ")

    # 把每个字节包装成一个独立的 token（bytes 对象）
    tokens = tuple(bytes([b]) for b in data)

    if not tokens:
        return {}

    # 整个文件就当成一个序列，出现 1 次
    return {tokens: 1}


def _get_pairs(token_counts: Mapping[tuple[bytes, ...], int]) -> dict[tuple[bytes, bytes], int]:
    """
    统计所有相邻 pair 的频率。
    token_counts: {tuple_of_tokens: count}
    返回: { (token_i, token_{i+1}): 总出现次数 }
    """
    pair_counts: dict[tuple[bytes, bytes], int] = {}
    for token_tuple, count in token_counts.items():
        if len(token_tuple) < 2:
            continue
        for i in range(len(token_tuple) - 1):
            pair = (token_tuple[i], token_tuple[i + 1])
            pair_counts[pair] = pair_counts.get(pair, 0) + count
    return pair_counts


def _choose_best_pair(pairs: Mapping[tuple[bytes, bytes], int]) -> tuple[bytes, bytes]:
    """
    选频率最高的 pair；如果有并列，用字节对的字典序打破平手（保证结果可重复）。
    """
    max_freq = max(pairs.values())
    candidates = [p for p, c in pairs.items() if c == max_freq]
    return min(candidates)


def _replace_in_tuple(
    tup: tuple[bytes, ...],
    pattern: tuple[bytes, bytes],
    replacement: bytes,
) -> tuple[bytes, ...]:
    """
    把元组 tup 里 **连续出现的 pattern** 都替换成一个 replacement。
    """
    if not pattern:
        return tup
    n = len(pattern)
    new_list: list[bytes] = []
    i = 0
    while i < len(tup):
        if i + n <= len(tup) and tup[i : i + n] == pattern:
            new_list.append(replacement)
            i += n
        else:
            new_list.append(tup[i])
            i += 1
    return tuple(new_list)


def _replace_in_tuple_keys(
    token_counts: Mapping[tuple[bytes, ...], int],
    pattern: tuple[bytes, bytes],
    replacement: bytes,
) -> dict[tuple[bytes, ...], int]:
    """
    在 token_counts 的所有 key (tuple) 中做替换，如果多个 key 变成相同的新 key，就把它们的 count 相加。
    """
    result: dict[tuple[bytes, ...], int] = {}
    for key, value in token_counts.items():
        new_key = _replace_in_tuple(key, pattern, replacement)
        result[new_key] = result.get(new_key, 0) + value
    return result


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    训练一个 byte-level BPE tokenizer。

    Args:
        input_path: 训练语料路径。
        vocab_size: 期望 vocab 大小（包括 special tokens）。
        special_tokens: 特殊 token 字符串列表（例如 ["<|endoftext|>"]）。

    Returns:
        vocab: {token_id: token_bytes}
        merges: [(token1_bytes, token2_bytes), ...] 按合并顺序排列
    """
    # 1. 初始 vocab：0..255 -> 单字节
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    next_id = 256

    # 2. 把 special_tokens 整体加进 vocab（不会被拆开）
    for tok in special_tokens:
        vocab[next_id] = tok.encode("utf-8")
        next_id += 1

    # 3. 从原始文件构造 token_counts（只基于字节，先把 special_tokens 从语料里去掉）
    token_counts = _read_corpus_as_byte_tuples(input_path, special_tokens)

    merges: list[tuple[bytes, bytes]] = []

    # 4. 主循环：直到 vocab_size，按频率最高的 pair 依次合并
    while len(vocab) < vocab_size:
        pairs = _get_pairs(token_counts)
        if not pairs:
            break  # 没有可合并的 pair 了

        best_pair = _choose_best_pair(pairs)
        b1, b2 = best_pair
        new_token = b1 + b2  # 合并后的新 token（bytes 串）

        # 5. 更新语料里的所有 tuple，把 best_pair 换成 new_token
        token_counts = _replace_in_tuple_keys(token_counts, best_pair, new_token)

        # 6. 把新 token 加入 vocab，记录 merge
        vocab[next_id] = new_token
        next_id += 1
        merges.append(best_pair)

    return vocab, merges