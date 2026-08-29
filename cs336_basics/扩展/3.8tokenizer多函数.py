from collections.abc import Iterable, Iterator
import cs336_basics.BPE.train_bpe as train_bpe

class Tokenizer:
    def __init__(self, vocab, merge, special_tokens=None):
        self.vocab = vocab
        self.merge = merge
        self.special_tokens = special_tokens
        if not self.special_tokens:
            return 
        
        next_id = len(vocab)
        for token in self.special_tokens:
            token_byte = token.encode("utf-8")
            if token_byte in self.vocab.values():
                continue
            self.vocab[next_id] = token_byte
            next_id += 1
                
    @classmethod
    def from_files(cls, vocab_path, merge_path, special_tokens=None):
        vocab = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for line in f:
                id_str, token_str = line.strip().split("\t")
                vocab[int(id_str)] = token_str.encode("utf-8")
        merge = []
        with open(merge_path, "r", encoding="utf-8") as f:
            for line in f:
                token1_str, token2_str = line.strip().split("\t")
                merge.append((token1_str.encode("utf-8"), token2_str.encode("utf-8")))
        return cls(vocab, merge, special_tokens)
    
    def encode(self, text:str) -> list[int]:
        tokens = [bytes([b]) for b in text.encode("utf-8")]
        for pair in self.merge:
            new_token = pair[0] + pair[1]
            tokens = self.apply_m(tokens, pair, new_token)

        result = []
        for i in tokens:
            a = [key for key, value in self.vocab.items() if value == i]
            if a:  # 确保a不是空列表
                result.append(a[0])
        return result
    
    def replace_m(self, lis, pattern, new_token):
        if not pattern:
            return lis
        n = len(pattern)
        new_list = []
        i = 0
        while i < len(lis):
            if i + n <= len(lis) and lis[i : i + n] == pattern:
                new_list.append(new_token)
                i += n
            else:
                new_list.append(lis[i])
                i += 1
        return new_list
        
    def replace_m(self, lis, pattern, new_token):
        if not pattern:
            return lis
        n = len(pattern)
        i = 0
        while i < len(lis):
            if i + n <= len(lis) and lis[i : i + n] == pattern:
                lis = lis[:i] + [new_token] + lis[i + n:]
                break
            i += 1
        return lis
    
    
    def apply_m(self, tokens, pair, new):
        while True:
            new__tokens = self.replace_m(tokens, pair, new)
            if new__tokens == tokens:
                break
            tokens = new__tokens
        return tokens
    
    def apply_m(self, tokens, pair, new):
        while True:
            found = False
            i = 0
            while i < len(tokens) - 1:
                if (tokens[i], tokens[i + 1]) == pair:
                    tokens = tokens[:i] + [new] + tokens[i + 2:]
                    found = True
                    break
                i += 1
            if not found:
                break
        return tokens
    
    def decode(self, ids: list[int]) -> str:
        tokens = ""
        for i in ids:
            for key, value in self.vocab.items():
                if i == key:
                    tokens += value.decode("utf-8")
                    break
            else:
                tokens += "\uFFFD"        
        return tokens

    def decode(self, ids: list[int]) -> str:
        tokens = ""
        for i in ids:
            if i in self.vocab.keys():
                tokens += self.vocab[i].decode("utf-8")
            else:
                tokens += "\uFFFD"        
        return tokens
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            ids = self.encode(text)
            for i in ids:
                yield i
if __name__ == "__main__":
    voacb, merge = train_bpe.train_bpe(
        input_path="data/TinyStoriesV2-GPT4-valid.txt",
        vocab_size=300,
        special_tokens=["<|endoftext|>"],
        desired_num_chunks=4,
    )
    tokenizer = Tokenizer(voacb, merge, special_tokens="<|endoftext|>")
    
    ids = tokenizer.encode("hello world")
    print(ids)
    print(tokenizer.decode(ids))

# 从file直接读取vocab和merge
if __name__ == "__main__":
    tokenizer = Tokenizer.from_files(
        vocab_path="vocab.txt",
        merge_path="merges.txt",
        special_tokens=["<|endoftext|>"],
    )
    ids = tokenizer.encode("hello world")
    print(tokenizer.decode(ids))

# 调用encode_iterable
# 假设 tokenizer 已经建好
with open("data/some_file.txt", "r", encoding="utf-8") as f:
    for id in tokenizer.encode_iterable(f):
        print(id)   # 每行被 encode 成的 id 会一个一个出来
##########################
with open("data/some_file.txt", "r", encoding="utf-8") as f:
    ids = list(tokenizer.encode_iterable(f))
# ids 就是整个文件被 encode 成的一个 list[int]
#########################
lines = ["first line", "second line", "third line"]
for id in tokenizer.encode_iterable(lines):
    print(id)