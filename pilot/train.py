from collections import Counter
from difflib import SequenceMatcher
from random import Random

import torch
from torch.nn.functional import cross_entropy
from torch.nn.utils.rnn import pad_sequence

from .data import ROOT, pairs, rows
from .features import key
from .model import Tagger, encode


def examples(split):
    for row in rows("fleet", split):
        yield row["words"], list(zip(row["delete"], row["punct"], strict=True))
    # Keep only pairs we can align without substitutions or insertions.
    for raw, target, _ in pairs("notation", split):
        words, edited = raw.split(), target.split()
        diff = SequenceMatcher(None, list(map(key, words)), list(map(key, edited)), autojunk=False)
        labels = []
        for op, a, b, c, d in diff.get_opcodes():
            if op == "delete":
                labels.extend([(1, -100)] * (b - a))
            elif op == "equal":
                labels.extend((0, max(0, " ,.?!".find(w[-1]))) for w in edited[c:d])
            else:
                break
        else:
            if words:
                yield words, labels


def batches(examples, vocab):
    data = [(encode(words, vocab), torch.tensor(y)) for words, y in examples]
    data.sort(key=lambda item: len(item[0]))
    for i in range(0, len(data), 96):
        xs, ys = zip(*data[i:i + 96])
        yield pad_sequence(xs, batch_first=True), pad_sequence(ys, batch_first=True, padding_value=-100)


def loss(model, x, y):
    logits = model(x).flatten(0, 1)
    labels = y.flatten(0, 1)
    return (cross_entropy(logits[:, :2], labels[:, 0])
            + cross_entropy(logits[:, 2:], labels[:, 1]))


def train():
    torch.set_num_threads(3)
    torch.manual_seed(42)
    rng = Random(42)
    data = list(examples("train"))
    counts = Counter(key(w) for words, _ in data for w in words)
    vocab = {w: i for i, (w, count) in enumerate(counts.most_common(), 2) if count >= 3}
    train_batches = list(batches(data, vocab))
    valid = list(batches(examples("validation"), vocab))
    model = Tagger(len(vocab) + 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    best = float("inf")
    print(f"{len(data)} training examples, {sum(p.numel() for p in model.parameters())} parameters")
    for epoch in range(1, 13):
        model.train()
        rng.shuffle(train_batches)
        for x, y in train_batches:
            optimizer.zero_grad()
            loss(model, x, y).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = sum(loss(model, x, y).item() for x, y in valid) / len(valid)
        print(f"epoch {epoch}, validation loss {score:.5f}", flush=True)
        if score < best:
            best = score
            torch.save(dict(vocab=vocab, weights=model.state_dict(), epoch=epoch,
                            training_rows=len(data), validation_loss=score), ROOT / "tiny.pt")


if __name__ == "__main__":
    train()
