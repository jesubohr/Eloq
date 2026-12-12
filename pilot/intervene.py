"""Run single-channel interventions on the public pilot splits."""

import json

import torch

from .data import ROOT, rows
from .editor import load
from .model import encode
from .render import deletions
from .train import batches, examples, loss


def deletion_score(model, vocab):
    correct = predicted = expected = 0
    for row in rows("fleet", "test"):
        words = row["words"]
        logits = model(encode(words, vocab).unsqueeze(0))[0]
        drop = deletions(words, logits[:, :2].softmax(-1)[:, 1].tolist(), 0.5)
        correct += sum(d and y for d, y in zip(drop, row["delete"], strict=True))
        predicted += sum(drop)
        expected += sum(row["delete"])
    return dict(correct=correct, predicted=predicted, expected=expected,
                f1=2 * correct / (predicted + expected))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, vocab = load()
    head = model.head
    original = head.weight.clone()
    valid = []

    def capture(module, inputs):
        valid.append((inputs[0], labels))

    hook = head.register_forward_pre_hook(capture)
    for x, labels in batches(examples("validation"), vocab):
        model(x)
    hook.remove()
    hidden = torch.cat([h[y[:, :, 0] != -100] for h, y in valid])
    rates = (hidden > 0).float().mean(0).tolist()

    def score(network, data):
        return sum(loss(network, x, y).item() for x, y in data) / len(data)

    baseline = score(head, valid)

    def trial(channel, scale):
        column = head.weight[:, channel]
        try:
            column.mul_(scale)
            value = score(head, valid)
        finally:
            column.copy_(original[:, channel])
        return dict(channel=channel, scale=scale, validation_loss=value,
                    delta=value - baseline)

    ablations = [dict(trial(i, 0), activation_rate=rate) for i, rate in enumerate(rates)]
    active = [a for a in ablations if a["activation_rate"] > 0]
    shortlist = sorted(active, key=lambda a: a["delta"])[:6]
    sweep = []
    for item in shortlist:
        for scale in (-0.5, 0.25, 0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 2):
            result = trial(item["channel"], scale)
            sweep.append(result)
            print(result, flush=True)
    assert torch.equal(head.weight, original)
    unchanged = dict(channel=None, scale=1, validation_loss=baseline, delta=0)
    best = min([unchanged, *ablations, *sweep], key=lambda a: a["validation_loss"])
    test = list(batches(examples("test"), vocab))

    def evaluate():
        return dict(loss=score(model, test), fleet_deletion=deletion_score(model, vocab))

    before = evaluate()
    if best["channel"] is not None:
        head.weight[:, best["channel"]].mul_(best["scale"])
    checkpoint = torch.load(ROOT / "tiny.pt", map_location="cpu", weights_only=True)
    checkpoint.update(weights=model.state_dict(), validation_loss=best["validation_loss"])
    torch.save(checkpoint, ROOT / "candidate.pt")
    model.load_state_dict(torch.load(ROOT / "candidate.pt", weights_only=True)["weights"])
    after = evaluate()
    report = dict(validation_tokens=len(hidden), baseline=unchanged, selected=best,
                  ablations=ablations, sweep=sweep, test=dict(baseline=before, selected=after))
    (ROOT / "interventions.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(unchanged, best, report["test"])


if __name__ == "__main__":
    main()
