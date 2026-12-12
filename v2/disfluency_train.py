"""Run with python -m v2.disfluency_train from the project root."""
from collections import Counter
from copy import deepcopy
import json
import random

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .disfluency import MODEL, VOCAB, features, key


def rows(split):
    path = MODEL.parents[1] / "pilot" / "cache" / "fleet" / f"{split}.jsonl"
    with path.open(encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            if row["lang"] == "en" and row["words"]:
                yield row


def batches(data, vocab):
    data = sorted(data, key=lambda r: len(r["words"]))
    for i in range(0, len(data), 96):
        batch = data[i:i + 96]
        x = [torch.tensor(features(r["words"], vocab)) for r in batch]
        y = [torch.tensor(r["delete"], dtype=torch.float32) for r in batch]
        yield pad_sequence(x, batch_first=True), pad_sequence(y, batch_first=True, padding_value=-1)


class Detector(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embed = nn.Embedding(size, 24, padding_idx=0)
        self.project = nn.Linear(41, 64)
        self.layers = nn.ModuleList(nn.Conv1d(64, 64, k, padding=k // 2) for k in (5, 3, 3))
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(64, 1)

    def encode(self, x):
        ids = x[:, :, 0]
        mask = (ids != 0).unsqueeze(-1)
        inputs = torch.cat((self.dropout(self.embed(ids)), x[:, :, 1:].float() * 3), -1)
        h = self.project(inputs).relu() * mask
        for layer in self.layers:
            z = layer(self.dropout(h).transpose(1, 2)).transpose(1, 2)
            h = (h + z).relu() * mask
        return h

    def forward(self, x):
        return self.head(self.encode(x)).squeeze(-1).sigmoid()


def f1(pred, y):
    return (2 * (pred * y).sum() / (pred.sum() + y.sum())).item()


@torch.no_grad()
def activations(model, valid):
    model.eval()
    return (torch.cat([model.encode(x)[y >= 0] for x, y in valid]),
            torch.cat([y[y >= 0] for _, y in valid]))


def fit(data, validation):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    random.seed(42)
    counts = Counter(key(w) for r in data for w in r["words"])
    vocab = {w: i + 2 for i, (w, n) in enumerate(counts.most_common()) if n >= 3}
    train_batches = list(batches(data, vocab))
    valid = list(batches(validation, vocab))
    model = Detector(len(vocab) + 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(3.0))
    best = -1
    for epoch in range(12):
        model.train()
        random.shuffle(train_batches)
        for x, y in train_batches:
            optimizer.zero_grad()
            logits = model.head(model.encode(x)).squeeze(-1)
            loss = loss_fn(logits[y >= 0], y[y >= 0])
            loss.backward()
            optimizer.step()
        h, y = activations(model, valid)
        logits = model.head(h).detach().flatten()
        score, bias = max((f1(logits + b / 10 >= 0, y), b / 10) for b in range(-16, 17))
        print(epoch, score, bias, flush=True)
        if score > best:
            best, chosen, offset, checkpoint = score, epoch, bias, deepcopy(model.state_dict())
    return checkpoint, vocab, chosen, offset


def train():
    torch.save(fit(list(rows("train")), rows("validation")), MODEL.with_suffix(".pt"))


if __name__ == "__main__":
    train()
    from .disfluency_export import export
    export()
