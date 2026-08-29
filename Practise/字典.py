a = {"apple":3, "banana":5, "pear":5}
max_key = None
max_value = float('-inf')
for key, value in a.items():
    if value > max_value:
        max_key = key
        max_value = value
print(max_key)
print(max(a.values()))

# 当value相同时，只能输出第一个
