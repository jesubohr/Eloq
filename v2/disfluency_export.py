"""Select one reversible intervention on Fleet validation before export."""
import json

import torch

from .disfluency import MODEL, VOCAB
from .disfluency_train import Detector, activations, batches, f1, rows


@torch.no_grad()
def sweep(model, valid):
    h, y = activations(model, valid)
    head = model.head
    original = head.weight.clone()

    def score():
        p = head(h).flatten() >= 0
        hits = (p * y).sum()
        return dict(f1=f1(p, y), precision=(hits / p.sum().clamp_min(1)).item(),
                    recall=(hits / y.sum().clamp_min(1)).item())

    baseline = score()
    trials = []
    for channel in range(h.size(1)):
        for scale in (0, 0.5, 1.5, 2):
            try:
                head.weight[:, channel].mul_(scale)
                trials.append(dict(channel=channel, scale=scale, **score()))
            finally:
                head.weight.copy_(original)
    assert torch.equal(head.weight, original)
    eligible = [t for t in trials if all(t[k] >= baseline[k] - .005 for k in ("precision", "recall"))]
    winner = max(eligible, key=lambda t: t["f1"], default=baseline)
    selected = None
    if winner["f1"] > baseline["f1"]:
        head.weight[:, winner["channel"]].mul_(winner["scale"])
        if score()["f1"] > baseline["f1"]:
            selected = winner
        else:
            head.weight.copy_(original)
    return dict(baseline=baseline, selected=selected, final=score(),
                active_fraction=(h > 0).float().mean(0).tolist(),
                mean_delete=h[y == 1].mean(0).tolist(), mean_keep=h[y == 0].mean(0).tolist(),
                trials=trials)


def export():
    checkpoint, vocab, epoch, offset = torch.load(MODEL.with_suffix(".pt"), weights_only=True)
    model = Detector(len(vocab) + 2)
    model.load_state_dict(checkpoint)
    with torch.no_grad():
        model.head.bias.add_(offset)
    valid = list(batches(rows("validation"), vocab))
    report = sweep(model, valid)
    report.update(epoch=epoch + 1, logit_offset=offset)
    print(report["baseline"], report["selected"])
    MODEL.with_suffix(".sweep.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    VOCAB.write_text(json.dumps(vocab), encoding="utf8")
    torch.onnx.export(model, valid[0][0][:1], str(MODEL), dynamo=False, opset_version=17,
                      input_names=["words"], output_names=["probabilities"],
                      dynamic_axes={"words": {1: "length"}, "probabilities": {1: "length"}})


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    export()
