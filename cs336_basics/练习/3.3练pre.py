import os
from typing import BinaryIO
from multiprocessing import Pool
import re

def find_chunk(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes
) -> list[int]:
    
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    boundaries[-1] = file_size

    mini_chunk_size = 4096
    for bi in range(1, len(boundaries) - 1):
        initial_position = boundaries[bi]
        file.seek(initial_position)
        while True:
            mini_chunk = file.read(mini_chunk_size)
            if mini_chunk == b"":
                boundaries[bi] = file_size
                break
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size
 
    return sorted(set(boundaries))

def pre_tokenization(args):
    filename, start, end, special_token = args
    with open(filename, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8")

    docs = re.split(re.escape(special_token), chunk)
    token_pattern = b"\w+|\S"

    token_counts = {}
    for doc in docs:
        if doc.strip():
            tokens = re.findall(token_pattern, doc)
            for token in tokens:
                token_counts[token] = token_counts.get(token, 0) + 1
    return token_counts

def merge_token(all_counts):
    total_counts = {}
    for counts in all_counts:
        for token, count in counts.items():
            total_counts[token] = total_counts.get(token, 0) + count
    return total_counts


