import argparse
import importlib
import json
import math
import re
import sys
from pathlib import Path
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def identity(text, style):
    return text


def rules(text, style):
    result = re.sub(r"^(?:uh|um)\s+", "", text)
    if not result or result == text:
        return text
    return result[0].upper() + result[1:] + ("" if result.endswith((".", "?", "!")) else ".")


def resolve(name):
    if name in ("identity", "rules"):
        return identity if name == "identity" else rules
    module, attr = name.split(":")
    return getattr(importlib.import_module(module), attr)


def missing(output, literals):
    return [s for s in literals if not re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", output)]


def cases():
    lines = Path(__file__).with_name("cases.txt").read_text(encoding="utf-8-sig").splitlines()
    for index, line in enumerate(lines, 1):
        style, kind, text, literals, *refs = line.split("|")
        if refs == ["="]:
            refs = [text]
        yield index, float(style), kind, text, literals.split(","), refs


def latency(samples):
    ordered = sorted(samples)
    return {f"p{p}": ordered[math.ceil(len(samples) * p / 100) - 1] / 1000
            for p in (50, 95, 99)}


def benchmark(model, repeats):
    rows = list(cases())
    for _, style, _, text, _, _ in rows:
        model(text, style)

    samples = []
    failures = []
    exact = clean = unchanged = safe = 0
    for run in range(repeats):
        for index, style, kind, text, literals, refs in rows:
            start = perf_counter_ns()
            output = model(text, style)
            samples.append(perf_counter_ns() - start)
            if not isinstance(output, str):
                raise TypeError(f"Case {index} requires a string result")
            if run:
                continue
            lost = missing(output, literals)
            exact += output in refs
            safe += not lost
            if kind == "clean":
                clean += 1
                unchanged += output == text
            if output not in refs or lost:
                failures.append(dict(case=index, style=style, kind=kind, text=text,
                                     output=output, accepted=refs, missing=lost))
    return dict(cases=len(rows), exact=exact, literals_pass=safe, clean=clean,
                clean_unchanged=unchanged, calls=len(samples), warm_us=latency(samples)), failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="rules")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--failures", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one repeat")
    summary, failures = benchmark(resolve(args.model), args.repeats)
    summary["model"] = args.model
    if args.failures:
        summary["failures"] = failures
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
