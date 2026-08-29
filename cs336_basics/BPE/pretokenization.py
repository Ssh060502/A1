import os
from typing import BinaryIO
from multiprocessing import Pool
import re


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]  #假设4段，那么就切4+1=5刀
    chunk_boundaries[-1] = file_size   #确保最后一刀的索引是文件大小

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time, 1KB=1024bytes, 4096是经典缓冲区, chunk_size很大，举例：250MB

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def pre_tokenize_chunk(args):
    filename, start, end, special_token = args   # args是tuple，要写出tuple是啥
    
    # 读取chunk
    with open(filename, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
    
    # 按特殊token切分成文档
    docs = re.split(re.escape(special_token), chunk)
    
    # 统计每个token的频率
    token_counts = {}
    token_pattern = r"\w+|\S"  
    
    for doc in docs:
        if doc.strip():
            tokens = re.findall(token_pattern, doc)
            for token in tokens:
                token_counts[token] = token_counts.get(token, 0) + 1
    
    return token_counts  #返回字典


def merge_counts(all_counts):
    """合并所有进程的统计结果"""
    total_counts = {}
    for counts in all_counts:
        for token, count in counts.items():
            total_counts[token] = total_counts.get(token, 0) + count
    return total_counts

def merge(
    input_path: str,
    desired_num_chunks: int = 4,
    split_special_token: str = "<|endoftext|>",
):
    """
    预分词入口：读文件 → 找边界 → 并行分 chunk 统计 → 合并。
    返回的 token_counts 格式为：{(tuple of tokens): 出现次数, ...}，供 BPE 的 get_pairs 使用。
    """
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, desired_num_chunks, split_special_token.encode())

    tasks = [(input_path, boundaries[i], boundaries[i + 1], split_special_token)
             for i in range(len(boundaries) - 1)]
    
    with Pool(min(desired_num_chunks, len(tasks))) as pool:
        results = pool.map(pre_tokenize_chunk, tasks)

    total_results = merge_counts(results)
    # 把 str -> count 转成 (tuple of chars) -> count，供 BPE get_pairs 用
    split_total_results = {}
    for token in total_results:
        key = tuple(bytes([b]) for b in token.encode("utf-8"))
        split_total_results[key] = total_results[token]

    return split_total_results