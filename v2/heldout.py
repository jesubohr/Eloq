"""Compare against frozen outputs on Barali's full 374-pair held-out split."""
from pathlib import Path
import json
from urllib.request import urlopen

from rapidfuzz.distance import Levenshtein
from pilot.data import CACHE
from pilot.runtime import polish as pilot
from .editor import polish

REVISION = "a587a62960bc40b24c717c2524d03062c9208ffa"


def load(name):
    path = CACHE / "barali" / (name + ".jsonl")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        url = f"https://raw.githubusercontent.com/AbhishekBarali/dictation-cleanup-dataset/{REVISION}/{name}.jsonl"
        with urlopen(url, timeout=30) as r:
            path.write_bytes(r.read())
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def evaluate(data, outputs):
    result = dict(exact=0, already_correct=0, preserved=0, closer=0, farther=0, char_edits=0)
    for row, output in zip(data, outputs, strict=True):
        raw, ref = row["input"], row["expected"]
        before = Levenshtein.distance(raw, ref)
        after = Levenshtein.distance(output, ref)
        result["already_correct"] += raw == ref
        result["preserved"] += raw == output == ref
        result["exact"] += output == ref
        result["char_edits"] += after
        result["closer"] += after < before
        result["farther"] += after > before
    return result


def main():
    data = load("heldout-374")
    assert len({r["id"] for r in data}) == len(data) == 374
    report = {}
    for name, editor in [("copy", lambda s, _:s), ("pilot", pilot), ("v2", polish)]:
        report[name] = evaluate(data, [editor(r["input"], .5) for r in data])
    for name in ["flow-ft", "gemma4-e2b", "qwen35-08b-base", "qwen35-9b", "s1-mini-own", "sotto-lfm25-own"]:
        results = {r["id"]:r["output"] for r in load("model-outputs/heldout-374/" + name)}
        assert len(results) == len(data)
        report[name] = evaluate(data, [results[r["id"]] for r in data])
    Path(__file__).with_name("heldout.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
