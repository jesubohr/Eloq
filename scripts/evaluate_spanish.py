"""Evaluate the installed Spanish pack without downloading any audio."""
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter_ns
from urllib.request import urlopen

from rapidfuzz.distance import Levenshtein

from pilot.data import CACHE, rows
from v2.disfluency import probabilities
from v2.disfluency_test import metrics
from v2.packs import load_pack
from v2.spanish import edit


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def fleet():
    _, session, vocab = load_pack("es")
    counts = [0, 0, 0]
    results = {"rules": Counter(), "neural": Counter()}
    for row in rows("fleet", "test", fleet_language="es"):
        words = [w.strip("¿¡.,?!:;").lower() for w in row["words"]]
        for score, label in zip(probabilities(words, (session, vocab)), row["delete"], strict=True):
            counts[0] += (score >= .5) * label
            counts[1] += score >= .5
            counts[2] += label
        target = tokens(" ".join(w for w, y in zip(words, row["delete"], strict=True) if not y))
        for mode, stats in results.items():
            output = tokens(edit(" ".join(words), .5, neural=mode == "neural"))
            stats["rows"] += 1
            stats["exact_words"] += output == target
            stats["word_errors"] += Levenshtein.distance(output, target)
            stats["target_words"] += len(target)
            if row["part"] == "B":
                stats["fluent_changed"] += output != target
    return dict(detector=metrics(counts), editor=results)


def transcripts(url):
    path = CACHE / url.rsplit("/", 1)[1]
    if not path.exists():
        with urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line and not line.startswith("audio_id\t"):
            yield line.split("\t")[-1]


def external(urls):
    stats = Counter()
    changes = Counter()
    for url in urls:
        for line in transcripts(url):
            words = tokens(line)
            text = " ".join(words)
            baseline = tokens(edit(text, .5, neural=False))
            output = tokens(edit(text, .5))
            stats["rows"] += 1
            stats["rules_changed"] += words != baseline
            stats["neural_changed"] += words != output
            stats["additional_changes"] += baseline != output
            changes.update(Counter(baseline) - Counter(output))
    return dict(stats, additional_removed_words=changes.total(), most_common=dict(changes.most_common(10)))


def main():
    report = fleet()
    report["colombia"] = external([
        f"https://openslr.trmal.net/resources/72/line_index_{group}.tsv"
        for group in ("female", "male")])
    report["ciempiess"] = external([
        "https://huggingface.co/datasets/ciempiess/ciempiess_test/resolve/"
        "c134fff8e3358fe542ea22384356d32634fb9b69/corpus/files/metadata_test.tsv"])
    durations = []
    for row in rows("fleet", "test", fleet_language="es"):
        text = " ".join(tokens(" ".join(row["words"])))
        start = perf_counter_ns()
        edit(text, .5)
        durations.append((perf_counter_ns() - start) / 1e6)
    durations.sort()
    report["warm_ms"] = {str(p): durations[int(p * len(durations))] for p in (.5, .95)}
    result = json.dumps(report, indent=2)
    print(result)
    Path("packs/es.results.json").write_text(result + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
