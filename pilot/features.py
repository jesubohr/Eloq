def key(token):
    return token.strip(".,?!").casefold()


def features_for(words, vocab):
    tokens = [key(w) for w in words]
    features = []
    for i, (word, token) in enumerate(zip(words, tokens)):
        features.append([
            vocab.get(token, 1), i == 0, i == len(words) - 1,
            token in tokens[i + 1:i + 5], token in tokens[max(0, i - 4):i],
            word.endswith(","), word.endswith((".", "!", "?")), word[0].isupper(),
            any(c.isdigit() for c in word),
        ])
    return features
