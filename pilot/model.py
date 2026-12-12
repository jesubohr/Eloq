import torch
from torch import nn

from .features import features_for


def encode(words, vocab):
    return torch.tensor(features_for(words, vocab), dtype=torch.long)


class Tagger(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 24, padding_idx=0)
        self.layers = nn.ModuleList([
            nn.Conv1d(32, 48, 5, padding=2),
            nn.Conv1d(48, 48, 5, padding=2),
            nn.Conv1d(48, 48, 3, padding=1),
        ])
        self.dropout = nn.Dropout(0.15)
        self.head = nn.Linear(48, 7)

    def forward(self, x):
        words = x[:, :, 0]
        mask = words.ne(0).unsqueeze(1)
        h = torch.cat([self.embedding(words), x[:, :, 1:].float()], dim=2)
        h = h.transpose(1, 2)
        for layer in self.layers:
            h = self.dropout(torch.relu(layer(h))) * mask
        return self.head(h.transpose(1, 2))
