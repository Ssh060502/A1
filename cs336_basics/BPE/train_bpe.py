import os
import re
from collections import defaultdict, Counter
import cs336_basics.BPE.pretokenization as pretokenization

def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str], desired_num_chunks: int = 4):
    merge = list()
    vocab = {i: bytes([i]) for i in range(256)}  # 初始字节词汇表
    next_id = 256
    
    for token in special_tokens:
        vocab[next_id] = token.encode("utf-8")
        next_id += 1

    # 获得原字典，只调用一次原始文档
    split_special_token = special_tokens[0] if special_tokens else "<|endoftext|>"
    token_counts = pretokenization.merge(
        input_path,
        desired_num_chunks=desired_num_chunks,
        split_special_token=split_special_token,
    )

    while len(vocab) < vocab_size:
        # 调用tuple词典找pairs
        pairs = get_pairs(token_counts)
        # 调用频率函数，找到频率最高的pairs
        chosen = get_freq(pairs)
        key1, key2 = chosen
        new_token = key1 + key2
        # 更新原词典
        token_counts = replace_in_tuple_keys(token_counts, chosen, new_token)

        vocab[next_id] = new_token
        next_id += 1

        merge.append(chosen)
        
    return vocab, merge

def get_pairs(token_counts):
    dic = {}
    for token, count in token_counts.items():  # 这里拿到出现次数
        for i in range(len(token) - 1):
            a = (token[i], token[i + 1])
            dic[a] = dic.get(a, 0) + count     # 每个 pair 出现了 count 次
    return dic

def get_freq(pairs):
    max_value = max(pairs.values())
    max_key = [key for key, value in pairs.items() if value == max_value]
    if len(max_key) == 1:
        chosen = max_key[0]
    else:
        chosen = max(max_key)
    return chosen

# 对于字典循环，调用每个tuple，拼成字典
def replace_in_tuple_keys(d, pattern, replacement):
    result = {}
    for key, value in d.items():
        new_key = _replace_in_tuple(key, pattern, replacement)
        result[new_key] = result.get(new_key, 0) + value  # 累加，不要覆盖
    return result

# 只处理字典里的每个tuple，创建新list，用于修改tuple
def _replace_in_tuple(tup, pattern, replacement):
    if not pattern:
        return tup
    n = len(pattern)
    new_list = []
    i = 0
    while i < len(tup):
        # 检查从 i 开始是否匹配 pattern
        if i + n <= len(tup) and tup[i : i + n] == pattern:
            new_list.append(replacement)
            i += n
        else:
            new_list.append(tup[i])
            i += 1
    return tuple(new_list)
if __name__ == "__main__":
    vocab, merge = train_bpe(
        input_path="data/TinyStoriesV2-GPT4-valid.txt",
        vocab_size=300,
        special_tokens=["<|endoftext|>"],
        desired_num_chunks = 4
    )
    print(vocab)
    print(merge)