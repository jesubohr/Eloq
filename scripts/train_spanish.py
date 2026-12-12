"""Train and export the Spanish deletion model with python -m scripts.train_spanish."""
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import torch

from pilot.data import rows
from v2.disfluency_train import Detector, fit


def plain(row):
    return dict(row, words=[w.strip("¿¡.,?!:;").lower() for w in row["words"]])


def main():
    train = list(rows("fleet", "train", fleet_language="es"))
    valid = [plain(r) for r in rows("fleet", "validation", fleet_language="es")]
    checkpoint, vocab, epoch, offset = fit(train + [plain(r) for r in train], valid)
    model = Detector(len(vocab) + 2)
    model.load_state_dict(checkpoint)
    model.eval()
    with torch.no_grad():
        model.head.bias.add_(offset)
    graph = BytesIO()
    torch.onnx.export(model, torch.ones((1, 8, 18), dtype=torch.long), graph,
                      dynamo=False, opset_version=17, input_names=["words"],
                      output_names=["probabilities"],
                      dynamic_axes={"words": {1: "length"}, "probabilities": {1: "length"}})
    folder = Path(__file__).resolve().parents[1] / "packs"
    with ZipFile(folder / "es.zip", "w") as pack:
        for name, data in [("rules.json", (folder / "es.json").read_bytes()),
                           ("vocab.json", json.dumps(vocab).encode()),
                           ("disfluency.onnx", graph.getvalue()),
                           ("NOTICE.md", (folder / "NOTICE.md").read_bytes())]:
            pack.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    print(f"Selected epoch {epoch + 1}, bias {offset}, vocabulary {len(vocab)}")


if __name__ == "__main__":
    main()
