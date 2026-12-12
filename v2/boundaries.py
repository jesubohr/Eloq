"""Word-aligned inference for Edge-Punct-Casing."""
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).parent
PIECES = {}
for index, line in enumerate((ROOT / "bpe.vocab").read_text(encoding="utf-8").splitlines()):
    piece, score = line.rsplit("\t", 1)
    PIECES[piece] = index, float(score)
WIDTH = max(map(len, PIECES))


@lru_cache(maxsize=16384)
def encode(word):
    text = "\u2581" + word
    if text in PIECES:
        return (PIECES[text][0],)
    if len(text) > 64:
        return (0,)
    # Choose the highest-scoring segmentation with the unigram vocabulary.
    best = [(0.0, ())]
    for end in range(1, len(text) + 1):
        score, path = best[-1]
        winner = (score - 30, path + (0,))
        for start in range(max(0, end - WIDTH), end):
            item = PIECES.get(text[start:end])
            if item:
                idx, cost = item
                previous, path = best[start]
                if previous + cost > winner[0]:
                    winner = previous + cost, path + (idx,)
        best.append(winner)
    return best[-1][1]


@lru_cache(maxsize=1)
def session():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(ROOT / "model.int8.onnx"), opts, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def pool():
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="punctuation")


def classify(words):
    if len(words) <= 80:
        return infer(words)
    # Each half sees the neighboring six words. Discard the overlap after inference.
    mid = len(words) // 2
    pending = pool().submit(infer, words[:mid+6])
    right = infer(words[mid-6:])
    left = pending.result()
    return tuple(a[:mid] + b[6:] for a, b in zip(left, right))


def infer(words):
    tokens, mask = [1], [1]
    for word in words:
        ids = encode(word.lower().strip(".,?!;:\"()"))
        tokens.extend(ids)
        mask.extend([1] + [0] * (len(ids) - 1))
    tokens.append(2)
    mask.append(1)
    case, punct = session().run(["active_case_logits", "active_punct_logits"], {
        "token_ids": np.asarray([tokens], np.int32), "valid_ids": np.asarray([mask], np.int32),
        "label_lens": np.asarray([len(words) + 2], np.int32)})
    def decode(logits):
        assert len(logits) == len(words)
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        return logits.argmax(1).tolist(), (1 / prob.sum(axis=1)).tolist()
    return *decode(case), *decode(punct)
