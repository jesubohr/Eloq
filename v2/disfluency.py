"""English word deletion scores. Load ONNX on the first nonempty input."""
import json
from functools import cache
from pathlib import Path

import numpy as np

MODEL = Path(__file__).with_suffix(".onnx")
VOCAB = MODEL.with_suffix(".vocab.json")


def key(word):
    return word.strip(".,?!:;").casefold().replace("’", "'")


def features(words, vocab):
    tokens = [key(w) for w in words]
    result = []
    for i, (word, token) in enumerate(zip(words, tokens)):
        ahead = tokens[i + 1:i + 9]
        behind = tokens[max(0, i - 8):i][::-1]
        result.append([
            vocab.get(token, 1), i == 0, i == len(words) - 1,
            word.endswith(","), word.endswith((".", "!", "?")),
            word[:1].isupper(), word.endswith(("-", "...")),
            token in {"um", "uh", "erm", "uhm", "ah", "er", "umm", "hmm"},
            token in ahead[4:], token in behind[4:],
            *[token in ahead[j:j + 1] for j in range(4)],
            *[token in behind[j:j + 1] for j in range(4)],
        ])
    return result


@cache
def _runtime():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"]), json.loads(
        VOCAB.read_text(encoding="utf8"))


def probabilities(words: list[str]) -> list[float]:
    if not words:
        return []
    session, vocab = _runtime()
    x = np.asarray([features(words, vocab)], dtype=np.int64)
    return session.run(None, {"words": x})[0][0].tolist()
