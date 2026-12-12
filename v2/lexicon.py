"""Learn local spelling preferences and clause endings from training prose."""
from collections import Counter, defaultdict
from functools import cache
import json
from pathlib import Path
import re

FILE = Path(__file__).with_name("context.json")
GROUPS = [s.split() for s in (
    "there their they're", "here hear", "whether weather", "two too to", "brake break",
    "you're your", "plain plane", "piece peace", "knead need", "board bored", "write right",
    "our hour", "meat meet", "week weak", "mail male", "sale sail", "mic mike",
    "than then", "site sight cite", "wear where", "principal principle", "which witch",
    "four for", "won one", "road rode", "role roll", "effect affect", "patients patience",
    "its it's", "new knew", "no know", "accept except", "allowed aloud", "past passed",
    "stationery stationary", "compliment complement", "loose lose", "course coarse",
    "by buy bye", "bare bear", "weight wait", "through threw", "pair pear", "fair fare",
    "read red", "night knight", "seam seem", "whole hole", "serial cereal", "sent scent cent",
    "ad add", "won't want", "sew so", "soul sole", "morning mourning", "sea see")]
CHOICES = {word: group for group in GROUPS for word in group}
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)*")


def fit():
    from urllib.request import urlretrieve
    import pyarrow.parquet as pq
    from pilot.data import CACHE
    path = CACHE / "rewrite.parquet"
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        urlretrieve("https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/"
                    "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa/data/smol-rewrite/train-00000-of-00001.parquet", path)
    contexts = defaultdict(Counter)
    endings = defaultdict(Counter)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        for row in batch.to_pylist():
            message = row["messages"][-1]["content"].lower().replace("’", "'")
            for clause, mark in re.findall(r"([^.!?\n]+)([.!?])", message):
                words = TOKEN.findall(clause)
                if len(words) < 3:
                    continue
                for k in (1, 2, 3):
                    endings[" ".join(words[:k])][mark] += 1
                    endings["$" + " ".join(words[-k:])][mark] += 1
                seq = ["^", "^", *words, "$", "$"]
                for i in range(2, len(seq)-2):
                    word = seq[i]
                    if word in CHOICES:
                        for ctx in features(seq, i):
                            contexts[ctx][word] += 1
    rules = {}
    for ctx, counts in contexts.items():
        winner, count = counts.most_common(1)[0]
        if count >= 5 and count / counts.total() >= .98:
            rules[ctx] = winner
    ends = {s: c.most_common(1)[0][0] for s, c in endings.items()
            if c.total() >= 6 and max(c.values()) / c.total() > .72 and c["."] < max(c.values())}
    FILE.write_text(json.dumps([rules, ends], separators=(",", ":")), encoding="utf8")
    print(len(rules), len(ends))


def features(seq, i):
    group = CHOICES[seq[i]][0]
    return (f"{group} {seq[i-1]} _ {seq[i+1]}", f"{group} {seq[i-2]} {seq[i-1]} _",
            f"{group} _ {seq[i+1]} {seq[i+2]}")


@cache
def lexicon():
    return json.loads(FILE.read_text(encoding="utf8"))


def ending(text):
    _, ends = lexicon()
    words = TOKEN.findall(text.lower())
    for k in (3, 2, 1):
        for key in [" ".join(words[:k]), "$" + " ".join(words[-k:])]:
            if key in ends:
                return ends[key]
    return "."


def correct(text):
    rules, _ = lexicon()
    words = text.split()
    seq = ["^", "^", *[w.lower().strip(".,!?") for w in words], "$", "$"]
    for i, raw in enumerate(words):
        source = seq[i+2]
        if source not in CHOICES or not raw.islower():
            continue
        if source in {"no", "know", "won't", "want", "two", "four", "one", "won", "for", "to", "by", "our", "hour", "cent"}:
            continue
        votes = [rules[k] for k in features(seq, i+2) if k in rules]
        if len(votes) >= 2 and len(set(votes)) == 1 and votes[0] != source:
            words[i] = votes[0] + raw[len(source):]
    return " ".join(words)


if __name__ == "__main__":
    fit()
