import os
import re
from collections import defaultdict, Counter
from multiprocessing import Pool
import cs336_basics.BPE.pretokenization as pretokenization

def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]):
    merge = list()
    vocab = {i: bytes([i]) for i in range(256)}  # 初始字节词汇表
    next_id = 256
    
    for token in special_tokens:
        vocab[next_id] = token.encode("utf-8")
        next_id += 1
    while len(vocab) < vocab_size:
        me, vo = merge_token(input_path)    
        vocab[next_id] = vo.encode("utf-8")
        merge.append(me)
    return vocab, merge

def merge_token(input_path:str):
    num_processes = 4
    special_token = "<|endoftext|>"
    with open(input_path, "rb") as f:
        boundaries = pretokenization.find_chunk_boundaries(f, num_processes, special_token)
    task = [(input_path, boundaries[i], boundaries[i+1], special_token) for i in range(len(boundaries) - 1)]
    with Pool(num_processes) as pool:
        results = pool.map(pretokenization.pre_tokenize_chunk, task)
    total_results = pretokenization.merge_counts(results)

    split_total_results = {}
    for token in total_results:
        split_total_results[tuple(token)] = total_results[token]

    dic = {}
    for token in split_total_results:
        for i in range(len(token) - 1):
            a = (token[i], token[i + 1])
            dic[a] = dic.get(a, 0) + 1
    max_value = max(dic.values())
    max_key = [key for key, value in dic.items() if value == max_value]
    if len(max_key) == 1:
        chosen = max_key[0]
    else:
        chosen = max(max_key)
        
    key1, key2 = chosen
    merge = key1 + key2
    split_total_results = replace_in_dict(split_total_results, max_key, merge)
    return merge, max_key

def replace_in_dict(original_dict, old_tuple, new_element):
    new_dict = {}
    old_len = len(old_tuple)
    
    for key, value in original_dict.items():
        key_list = list(key)
        new_key_list = []
        i = 0
        while i < len(key_list):
            # 检查当前位置开始的子序列是否等于 old_tuple
            if i <= len(key_list) - old_len and tuple(key_list[i:i+old_len]) == old_tuple:
                # 如果匹配，添加新元素，跳过 old_len 个元素
                new_key_list.append(new_element)
                i += old_len
            else:
                # 不匹配，添加当前元素
                new_key_list.append(key_list[i])
                i += 1
        
        new_key = tuple(new_key_list)
        # 合并相同key的计数
        if new_key in new_dict:
            new_dict[new_key] += value
        else:
            new_dict[new_key] = value
    
    return new_dict
            