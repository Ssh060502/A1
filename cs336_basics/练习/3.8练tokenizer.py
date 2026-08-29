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
    
    def round_m(self, token):
        while True:
            new_list = list(token)
            a = [(new_list[i], new_list[i+1]) for i in range(len(new_list) - 1)]
            for j in a:
                if j in self.merge:
                    first, second = j
                    new_token = first + second
                    new_list = self.replace_m(new_list, j, new_token)
                    break
            break
        return new_list
    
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
    
    def round_m(self, token):
        current = list(token)
        while True:
            found = False
            i = 0
            while i < len(current) - 1:
                if (current[i], current[i + 1]) in self.merge:
                    pair = current[i] + current[i + 1]
                    current = current[:i] + [pair] + current[i + 2:]
                    found = True
                    break
                i += 1
            if not found:
                break
        return current
    
    def round_m(self, token):
        current = list(token)
        while True:
            found = False
            i = 0
            while i < len(current) - 1:
                pair = (current[i], current[i + 1])
                if pair in self.merge:
                    new = pair[0] + pair[i]
                    current = self.replace_m(current, pair, new)
                    found = True
                    break
                i += 1
            if not found:
                break
        return current
    
    def apply_m(self, tokens, pair, new):
        while True:
            new__tokens = self.replace_m(tokens, pair, new)
            if new__tokens == tokens:
                break
            tokens = new__tokens
        return tokens
    #为什么都是调用replace_m，结构不同？
    # round_m找到自己pattern后(merge里），自己列表==自己pattern，更新，一定找得到。之后再找下一个自己pattern(从merge里)
    # apply_m是在replace里面，自己列表==merge pattern，所以可能找不到
    
                
    

        

    
    
        
