a = {"apple":3, "banana":4}
b = {}
for token in a:
    b[tuple(token)] = a[token]
print(b)
