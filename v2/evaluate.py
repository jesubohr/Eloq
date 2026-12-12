"""Public evaluation by default. The private test requires --murmur."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter_ns
from random import Random
import numpy as np
from rapidfuzz.distance import Levenshtein

from pilot.data import pairs
from pilot.evaluate import score
from pilot.stress import english, words
from bench.run import benchmark
from .editor import polish

ROOT = Path(__file__).parent


def public():
    report = {}
    for ds, split in [('kanso','data/test'), ('fleet','test'), ('notation','test')]:
        groups = defaultdict(list)
        data = list(pairs(ds, split))
        outputs = []
        for i, (raw, ref, kind) in enumerate(data):
            groups[kind].append(i)
            if ds == 'kanso' and kind != 'clean':
                groups['formatting'].append(i)
            if ds == 'fleet':
                groups['all'].append(i)
            outputs.append(polish(raw, .5))
        report[ds] = {}
        for name, indices in groups.items():
            subset = [data[i] for i in indices]
            rendered = [outputs[i] for i in indices]
            scores = score(subset, rendered)
            scores['character_edits'] = sum(Levenshtein.distance(b, output) for (_, b, _), output in zip(subset, rendered))
            report[ds][name] = scores
            print(ds, name, scores['exact'], '/', scores['n'], 'damage', scores['damaged'], flush=True)
    return report


def time_editor():
    rng = Random(42)
    pool = [raw for raw, _, _ in pairs("fleet", "validation")]
    result = {}
    for length in [8, 32, 128]:
        texts = []
        for _ in range(200):
            buf = []
            while len(buf) < length:
                buf.extend(rng.choice(pool).split())
            texts.append(" ".join(buf[:length]))
        for style in [0, .5, 1, "uncased"]:
            if style == "uncased":
                texts = [text.lower().translate(str.maketrans("", "", ".,?!;:")) for text in texts]
            level = .5 if style == "uncased" else style
            for text in texts[:20]:
                polish(text, level)
            times = []
            for _ in range(3):
                rng.shuffle(texts)
                for text in texts:
                    start = perf_counter_ns()
                    polish(text, level)
                    times.append((perf_counter_ns()-start)/1e6)
            result[f"{length}/{style}"] = np.percentile(times, [50, 95, 99], method="inverted_cdf").round(4).tolist()
            print(length, style, result[f"{length}/{style}"], flush=True)
    return result


def stress():
    stats = defaultdict(lambda: dict(n=0, raw=0, edited=0, better=0, worse=0))
    for row in english():
        raw = row["hypothesis"]
        target = words(row["ref_text_raw"])
        if row["error"] or not raw or not target:
            continue
        a = Levenshtein.distance(words(raw), target)
        b = Levenshtein.distance(words(polish(raw, .5)), target)
        for name in ('all', 'severe' if a/len(target) > .3 else 'other'):
            x = stats[name]
            x['n'] += 1
            x['raw'] += a
            x['edited'] += b
            x['better'] += b < a
            x['worse'] += b > a
    return dict(stats)


def private():
    from pilot.murmur import reviewed, score as private_score
    data = reviewed()
    result = {}
    for style in [0, .5, 1]:
        outputs = [polish(raw, style) for raw, _ in data]
        result[style] = private_score(data, outputs)
        result[style]['clean_retained'] = sum(polish(ref, style) == ref for _, ref in data)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--murmur', action='store_true')
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    report = public()
    report['smoke'] = benchmark(polish, 1)[0]
    print(report['smoke'])
    if args.full:
        report['stress'] = stress()
        report['warm_ms'] = time_editor()
    if args.murmur:
        report['murmur'] = private()
        print(report['murmur'])
    path = ROOT / ('results.json' if args.full else 'development.json')
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
