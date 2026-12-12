"""Compare CPU runtimes on the same trained weights, inputs and renderer."""

import json
from random import Random

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
import torch

from .data import ROOT, pairs
from .editor import MODEL, VOCAB, polish
from .evaluate import timings
from .features import features_for
from .runtime import via_onnx


def inputs(words):
    return {"tokens": np.asarray([features_for(words, VOCAB)], dtype=np.int64)}


class Calibration(CalibrationDataReader):
    def __init__(self):
        sample = Random(42).sample(list(pairs("fleet", "train")), 256)
        self.rows = iter(inputs(raw.split()) for raw, _, _ in sample)

    def get_next(self):
        return next(self.rows, None)


class Export(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = MODEL

    def forward(self, tokens):
        logits = self.model(tokens)[0]
        delete = logits[:, :2].softmax(-1)[:, 1]
        confidence, mark = logits[:, 2:].softmax(-1).max(-1)
        return delete, confidence, mark


def main():
    torch.set_num_threads(1)
    fp = ROOT / "tiny.onnx"
    int8 = ROOT / "tiny.int8.onnx"
    torch.onnx.export(Export().eval(), torch.ones((1, 8, 9), dtype=torch.long), str(fp),
                      input_names=["tokens"], dynamic_axes={"tokens": {1: "length"}},
                      opset_version=17, dynamo=False)
    quantize_static(str(fp), str(int8), Calibration(), op_types_to_quantize=["Conv", "MatMul"],
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
    (ROOT / "vocab.json").write_text(json.dumps(VOCAB, ensure_ascii=False), encoding="utf-8")
    data = [item for ds in ["fleet", "notation"] for item in pairs(ds, "validation")]
    reference = [polish(raw, 0.5) for raw, _, _ in data]
    report = dict(onnxruntime=ort.__version__, vocab_bytes=(ROOT / "vocab.json").stat().st_size,
                  validation_rows=len(data), runtimes={})
    for path, editor in [(ROOT / "tiny.pt", polish), (fp, via_onnx(fp)), (int8, via_onnx(int8))]:
        output = [editor(raw, 0.5) for raw, _, _ in data]
        report["runtimes"][path.name] = dict(
            bytes=path.stat().st_size, warm_ms=timings(editor),
            differs_from_torch=sum(a != b for a, b in zip(reference, output)),
            exact=sum(o == target for o, (_, target, _) in zip(output, data)))
    (ROOT / "runtimes.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
