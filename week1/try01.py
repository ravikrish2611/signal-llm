import torch

# 1. Our entire training book is one word.
word = "bandana"
letters = sorted(set(word))
print("Letters in table order:", letters)

# 2. Put two copies of the word side by side, one shifted left.
pairs = list(zip(word, word[1:]))
print("Neighbours:", pairs)

# 3. Count each pair in a table. Rows mean now, columns mean next.
counts = torch.zeros(len(letters), len(letters), dtype=torch.int64)
for current, following in pairs:
    row = letters.index(current)
    column = letters.index(following)
    counts[row, column] += 1

print("Counts:", counts)
assert counts.sum().item() == len(word) - 1

# 4. Read one row as probabilities.
current = "a"
row = counts[letters.index(current)]
if row.sum() == 0:
    print("No observed successor for", current)
else:
    probabilities = row.float() / row.sum()
    for letter, chance in zip(letters, probabilities):
        print(f"After {current}, chance of {letter} = {chance.item():.0%}")
    assert torch.isclose(probabilities.sum(), torch.tensor(1.0))
print("PASS 01")

print(word, word[1:])
for left, right in pairs:
    if left == "a":
        print("a was followed by", right)
