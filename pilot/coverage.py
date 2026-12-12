"""Estimate which references need more than deletion, casing and punctuation."""

import json
import re

from .data import ROOT, pairs
from .normalize import normalize


def possible(raw, target):
    def tokens(text):
        return re.findall(r"\w+", text.casefold())

    source = iter(tokens(raw))
    return all(word in source for word in tokens(target))


def main():
    results = {}
    for ds, split in [("notation", "test"), ("fleet", "test"), ("kanso", "data/test")]:
        data = list(pairs(ds, split))
        if ds == "kanso":
            data = [(a, b, c) for a, b, c in data if c != "clean"]
        results[ds] = dict(rows=len(data), delete_only=sum(possible(a, b) for a, b, _ in data),
                           with_normalizer=sum(possible(normalize(a), b) for a, b, _ in data))
    (ROOT / "coverage.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(results)


if __name__ == "__main__":
    main()
