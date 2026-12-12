"""Score only manually reviewed pairs. Never write transcript text to reports."""

from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re

from rapidfuzz.distance import Levenshtein
import torch

from .data import CACHE, ROOT
from .editor import load, predict
from .render import render


def reviewed():
    approved = set(json.loads((CACHE / "murmur-reviewed.json").read_text()))
    history = Path(os.environ["APPDATA"]) / "com.murmur.app" / "history.jsonl"
    pairs = []
    with history.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            pair = [row["raw"], row["cleaned"]]
            digest = hashlib.sha256(json.dumps(pair, ensure_ascii=False).encode()).hexdigest()
            if digest in approved and row["cleanupUsed"]:
                approved.remove(digest)
                pairs.append(pair)
    if approved or not pairs:
        raise ValueError("The reviewed set has changed. Review the missing pairs before scoring.")
    return pairs


def score(pairs, outputs):
    def tokens(s):
        return re.findall(r"[\w']+", s.casefold().replace("’", "'"))

    changes = []
    word_errors = 0
    for (raw, target), output in zip(pairs, outputs, strict=True):
        changes.append(Levenshtein.distance(output, target) - Levenshtein.distance(raw, target))
        word_errors += Levenshtein.distance(tokens(output), tokens(target))
    return dict(exact=sum(out == pair[1] for pair, out in zip(pairs, outputs)),
                character_edits=sum(Levenshtein.distance(out, pair[1]) for pair, out in zip(pairs, outputs)),
                word_edits=word_errors, closer=sum(d < 0 for d in changes),
                farther=sum(d > 0 for d in changes), tied=changes.count(0))


def main():
    torch.set_num_threads(1)
    pairs = reviewed()
    result = dict(n=len(pairs), copy=score(pairs, [raw for raw, _ in pairs]))
    outputs = {}
    for name in ("tiny", "candidate"):
        model, vocab = load(ROOT / f"{name}.pt")
        editor = partial(render, style=0.5, predictor=partial(predict, model=model, vocab=vocab))
        outputs[name] = [editor(raw) for raw, _ in pairs]
        result[name] = score(pairs, outputs[name])
        result[name]["clean_retained"] = sum(editor(target) == target for _, target in pairs)
    result["different_outputs"] = sum(a != b for a, b in zip(outputs["tiny"], outputs["candidate"]))
    (ROOT / "murmur-results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
