import torch

from .data import ROOT
from .model import Tagger, encode
from .render import render


def load(path=ROOT / "tiny.pt"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vocab = checkpoint["vocab"]
    model = Tagger(len(vocab) + 2)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), vocab


MODEL, VOCAB = load()


@torch.inference_mode()
def predict(words, model=MODEL, vocab=VOCAB):
    logits = model(encode(words, vocab).unsqueeze(0))[0]
    deletion = logits[:, :2].softmax(-1)[:, 1].tolist()
    prob, mark = logits[:, 2:].softmax(-1).max(-1)
    return deletion, prob.tolist(), mark.tolist()


def polish(text, style, *, neural=True, numbers=True):
    return render(text, style, predict, neural=neural, numbers=numbers)
