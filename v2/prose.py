import json
from functools import cache
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).parent


@cache
def runtime():
    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    model = ort.InferenceSession(str(ROOT / 'prose.onnx'), options, providers=['CPUExecutionProvider'])
    return model, json.loads((ROOT / 'prose.json').read_text(encoding='utf8'))


def predict(words):
    model, vocab = runtime()
    tokens = [vocab.get(w.lower().strip(".,?!:;()\""), 1) for w in words]
    scores = model.run(None, {'x': np.asarray([tokens], dtype=np.int64)})[0][0]
    def softmax(x):
        p = np.exp(x - x.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)
    return softmax(scores[:, :6]), softmax(scores[:, 6:])[:, 1]
