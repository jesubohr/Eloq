"""Evaluate the frozen ONNX model on public English Fleet test rows."""
from collections import defaultdict
import json
import sys
from time import perf_counter_ns

from .disfluency import MODEL, probabilities


def metrics(counts):
    tp, predicted, expected = counts
    return dict(correct=tp, predicted=predicted, expected=expected,
                precision=tp / predicted if predicted else None,
                recall=tp / expected if expected else None,
                f1=2 * tp / (predicted + expected) if predicted + expected else None)


def main():
    assert probabilities([]) == []
    assert len(probabilities(["hello"])) == 1
    totals = defaultdict(lambda: [0, 0, 0])
    sample = []
    path = MODEL.parents[1] / "pilot/cache/fleet/test.jsonl"
    with path.open(encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            if row["lang"] != "en":
                continue
            words = row["words"]
            if len(sample) < 32:
                sample.extend(words[:32 - len(sample)])
            for p, y in zip(probabilities(words), row["delete"], strict=True):
                assert 0 <= p <= 1
                for part in ("all", row["part"]):
                    counts = totals[part]
                    counts[0] += (p >= 0.5) * y
                    counts[1] += p >= 0.5
                    counts[2] += y
    assert len(sample) == 32
    times = []
    for _ in range(1000):
        start = perf_counter_ns()
        probabilities(sample)
        times.append((perf_counter_ns() - start) / 1e6)
    assert "torch" not in sys.modules
    times.sort()
    report = dict(test={k: metrics(v) for k, v in totals.items()},
                  warm_32_words_ms=dict(median=times[499], p95=times[949]),
                  onnx_bytes=MODEL.stat().st_size)
    print(report)
    MODEL.with_suffix(".results.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
