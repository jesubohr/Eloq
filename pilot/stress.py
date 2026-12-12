"""Compare word errors before and after editing the same ASR output."""

from collections import Counter, defaultdict
import json
import re
from urllib.request import urlopen

import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein

from .data import CACHE, ROOT
from .runtime import polish


def english():
    revision = "466321ffc93aefcb82ca55e8b701a08ae734d400"
    path = CACHE / f"koedesk-{revision}.parquet"
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        url = f"https://huggingface.co/datasets/koedesk/stt-bench/resolve/{revision}/data/transcriptions.parquet"
        with urlopen(url, timeout=90) as response:
            path.write_bytes(response.read())
    return pq.read_table(path, columns=["engine", "utt_id", "hypothesis", "ref_text_raw", "error"],
                         filters=[("lang", "=", "en")]).to_pylist()


def words(text):
    return re.findall(r"\w+(?:'\w+)*", text.lower().replace("’", "'"))


def main():
    stats = defaultdict(Counter)
    utterances = set()
    skipped = 0
    for row in english():
        raw = row["hypothesis"]
        target = words(row["ref_text_raw"])
        if row["error"] or not raw or not target:
            skipped += 1
            continue
        utterances.add(row["utt_id"])
        before = Levenshtein.distance(words(raw), target)
        after = Levenshtein.distance(words(polish(raw, 0.5)), target)
        rate = before / len(target)
        bucket = "zero" if not before else "up_to_10" if rate <= .10 else "up_to_30" if rate <= .30 else "over_30"
        for group in ["all", bucket, row["engine"]]:
            stats[group].update(n=1, reference_words=len(target), raw_errors=before, edited_errors=after,
                                better=int(after < before), worse=int(after > before))
    result = dict(unique_utterances=len(utterances), skipped=skipped, scores=stats)
    (ROOT / "stress.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(len(utterances), skipped, stats["all"], stats["over_30"])


if __name__ == "__main__":
    main()
