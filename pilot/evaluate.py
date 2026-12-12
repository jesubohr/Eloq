from collections import defaultdict
from math import ceil
import json
import platform
from random import Random
from time import perf_counter_ns

import torch

from .data import COMPETITORS, ROOT, pairs, rows
from .editor import MODEL, predict
from .render import deletions
from .runtime import WEIGHTS, via_onnx
from .train import examples


def canonical(text):
    return " ".join(text.split())


def score(data, outputs):
    clean = fixed = damaged = 0
    for (raw, target, _), output in zip(data, outputs, strict=True):
        correct = canonical(output) == canonical(target)
        if canonical(raw) == canonical(target):
            clean += 1
            damaged += not correct
        else:
            fixed += correct
    return dict(n=len(data), exact=clean - damaged + fixed, originally_exact=clean,
                repaired=fixed, damaged=damaged)


def deletion_test():
    counts = defaultdict(lambda: [0, 0, 0])
    for row in rows("fleet", "test"):
        words = row["words"]
        drop = deletions(words, predict(words)[0], 0.5)
        c = counts[row["part"]]
        for d, y in zip(drop, row["delete"], strict=True):
            c[0] += d and y
            c[1] += d
            c[2] += y
    return {k: dict(correct=tp, predicted=p, expected=y, f1=round(2 * tp / (p + y), 4)
                    if p + y else None) for k, (tp, p, y) in counts.items()}


def quality():
    polish = via_onnx(WEIGHTS)
    suite = {}
    train = {canonical(" ".join(words)).casefold() for words, _ in examples("train")}
    for dataset, split in [("fleet", "test"), ("notation", "test"), ("kanso", "data/test")]:
        data = list(pairs(dataset, split))
        groups = defaultdict(list)
        for i, (_, _, kind) in enumerate(data):
            groups[kind].append(i)
        if dataset == "kanso":
            meta = list(rows(dataset, split))
            groups["formatting"] = [i for i, row in enumerate(meta) if row["track"] == "formatting"]
        else:
            groups["all"] = list(range(len(data)))
        outputs = {
            "rules": [polish(raw, 0.5, neural=False) for raw, _, _ in data],
            "no_numbers": [polish(raw, 0.5, numbers=False) for raw, _, _ in data],
            "hybrid": [polish(raw, 0.5) for raw, _, _ in data],
        }
        if dataset == "kanso":
            for name in COMPETITORS:
                predictions = {r["id"]: r["output"] for r in rows(dataset, "results/" + name)}
                assert len(predictions) == len(meta) == len(set(r["id"] for r in meta))
                outputs[name] = [predictions[r["id"]] for r in meta]
        suite[dataset] = {}
        for group, indices in groups.items():
            subset = [data[i] for i in indices]
            suite[dataset][group] = {
                name: score(subset, [results[i] for i in indices]) for name, results in outputs.items()
            }
            suite[dataset][group]["train_input_matches"] = sum(
                canonical(raw).casefold() in train for raw, _, _ in subset)
    return suite


def timings(editor):
    rng = Random(42)
    pool = [raw for raw, _, _ in pairs("fleet", "validation")]
    result = {}
    for length in (8, 32, 128):
        texts = []
        for _ in range(200):
            words = []
            while len(words) < length:
                words.extend(rng.choice(pool).split())
            texts.append(" ".join(words[:length]))
        for text in texts[:20]:
            editor(text, 0.5)
        times = []
        for _ in range(5):
            rng.shuffle(texts)
            for text in texts:
                start = perf_counter_ns()
                editor(text, 0.5)
                times.append((perf_counter_ns() - start) / 1e6)
        times.sort()
        result[length] = {f"p{p}": round(times[ceil(len(times) * p / 100) - 1], 4)
                          for p in (50, 95, 99)}
    return result


def main():
    torch.set_num_threads(1)
    info = torch.load(ROOT / "tiny.pt", weights_only=True)
    report = dict(python=platform.python_version(), os=platform.platform(), cpu=platform.processor(),
                  torch=torch.__version__, threads=torch.get_num_threads(),
                  parameters=sum(p.numel() for p in MODEL.parameters()),
                  checkpoint_bytes=(ROOT / "tiny.pt").stat().st_size,
                  training_rows=info["training_rows"], epoch=info["epoch"],
                  runtime=WEIGHTS.name, scores=quality(), deletion=deletion_test(),
                  warm_ms=timings(via_onnx(WEIGHTS)))
    (ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for dataset, groups in report["scores"].items():
        for name, group in groups.items():
            print(dataset, name, {k: v["exact"] if isinstance(v, dict) else v for k, v in group.items()})
    print(report["deletion"], report["warm_ms"])


if __name__ == "__main__":
    main()
