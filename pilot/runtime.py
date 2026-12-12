"""ONNX inference with no training dependencies."""

from functools import lru_cache, partial
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .features import features_for
from .render import render


@lru_cache(maxsize=2)
def via_onnx(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    vocab = json.loads(path.with_name("vocab.json").read_text(encoding="utf-8"))

    def predict(words):
        inputs = {"tokens": np.asarray([features_for(words, vocab)], dtype=np.int64)}
        return [out.tolist() for out in session.run(None, inputs)]

    return partial(render, predictor=predict)


WEIGHTS = Path(__file__).with_name("tiny.onnx")


def polish(text: str, style: float) -> str:
    return via_onnx(WEIGHTS)(text, style)
