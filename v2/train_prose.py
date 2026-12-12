"""Train an English case and punctuation model with masked word embeddings."""
from collections import Counter
import json
import random
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

from pilot.data import CACHE

ROOT = Path(__file__).parent
TOKEN = re.compile(r"([a-zA-Z0-9]+(?:['’-][a-zA-Z0-9]+)*)([,.:?!]?)")
PUNCT = " ,.:?!"


def corpus():
    data = []
    counts = Counter()
    for batch in pq.ParquetFile(CACHE / "rewrite.parquet").iter_batches(batch_size=2048):
        for item in batch.to_pylist():
            text = item["messages"][-1]["content"]
            for line in text.splitlines():
                tokens = TOKEN.findall(line)
                if not 4 <= len(tokens) <= 100 or tokens[-1][1] not in (".", "!", "?"):
                    continue
                words = [w.lower() for w, _ in tokens]
                counts.update(words)
                data.append((words, [PUNCT.index(p) for _, p in tokens], [int(w[0].isupper()) for w, _ in tokens]))
    vocab = {word:i for i,(word,_) in enumerate(counts.most_common(22000),2)}
    return vocab, data


class Prose(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embed = nn.Embedding(size, 40, padding_idx=0)
        self.blocks = nn.ModuleList([nn.Conv1d(40, 40, 5, padding=2*d, dilation=d) for d in (1, 1, 2, 4)])
        self.drop = nn.Dropout(.12)
        self.out = nn.Linear(40, 8)

    def forward(self, x):
        h = self.embed(x).transpose(1, 2)
        valid = (x != 0).unsqueeze(1)
        for layer in self.blocks:
            h = (h + layer(self.drop(h))).relu() * valid
        return self.out(h.transpose(1, 2))


def main():
    torch.manual_seed(11)
    rng = random.Random(11)
    torch.set_num_threads(4)
    vocab, data = corpus()
    rng.shuffle(data)
    print(len(data), len(vocab), flush=True)
    def pack(items):
        items.sort(key=lambda v:len(v[0]))
        for pos in range(0,len(items),128):
            chunk = items[pos:pos+128]
            x = np.zeros((len(chunk),len(chunk[-1][0])),dtype=np.int64)
            p = np.full_like(x,-100)
            c = p.copy()
            for i,(words,marks,cases) in enumerate(chunk):
                x[i,:len(words)] = [vocab.get(w,1) for w in words]
                p[i,:len(words)] = marks
                c[i,:len(words)] = cases
            yield torch.from_numpy(x),torch.from_numpy(p),torch.from_numpy(c)
    valid = list(pack(data[:3000]))
    train = list(pack(data[3000:]))
    del data
    model = Prose(len(vocab)+2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    def step(x, p, c):
        logits = model(x).flatten(0,1)
        return nn.functional.cross_entropy(logits[:,:6],p.flatten()) + .5*nn.functional.cross_entropy(logits[:,6:],c.flatten())
    best = float('inf')
    for epoch in range(6):
        rng.shuffle(train)
        model.train()
        for x,p,c in train:
            x = x.masked_fill((torch.rand(x.shape)<.035)&(x>0),1)
            optimizer.zero_grad()
            step(x,p,c).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = sum(step(*b).item() for b in valid)/len(valid)
        print(epoch,loss,flush=True)
        if loss < best:
            best = loss
            (ROOT/'prose.json').write_text(json.dumps(vocab),encoding='utf8')
            torch.onnx.export(model,valid[0][0][:1],str(ROOT/'prose.onnx'),input_names=['x'],output_names=['out'],
                              dynamic_axes={'x':{1:'length'},'out':{1:'length'}},opset_version=17,dynamo=False)
        if epoch == 3:
            optimizer.param_groups[0]['lr'] = .0015


if __name__ == '__main__':
    main()
