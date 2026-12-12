# Transcript polishing benchmark

Run these commands from the project root with Python 3.11 or later. The runner uses only the standard library.

```sh
python bench/run.py --model identity
python bench/run.py --model rules
python bench/run.py --model mymodule:func --repeats 30 --failures
python -B bench/test_run.py
```

Place mymodule.py in the project root or use an importable dotted module path. The runner puts the project root first on sys.path. Load weights once when the module loads. Include tokenization, inference, decoding and any cleanup inside the synchronous call. Return a string. The runner stops on exceptions or invalid return types.

```python
def func(text: str, style: float) -> str:
    return text
```

Identity returns the input. Rules removes a lowercase leading uh or um, capitalizes the next character and adds terminal punctuation when needed. Both ignore style.

## Cases

Each line in cases.txt contains the style, category, input, comma-separated required literals and one or more accepted outputs. Separate fields with a vertical bar. Use = for unchanged text. The line number identifies the case.

The 36 original English cases split evenly across minimal cleanup (0), balanced editing (0.5) and polished writing (1). Each group includes four clean inputs and two speech recognition errors. Different prompts exercise each style, so these results cannot isolate the effect of changing style.

## Read the JSON

- exact counts outputs that match any reference character for character. Valid rewrites outside the reference set can miss.
- literals_pass counts cases where every required literal appears with matching case and no adjacent word characters. This check also tests conversions such as spoken amounts. It cannot detect every contradiction, extra digit after a separator or URL extension.
- clean_unchanged counts inputs the model leaves intact among the clean cases.
- --failures includes each miss with its case number, style, category, input, output, references and missing literals.

The runner warms up on the full set once, then times each call from input string to returned string with perf_counter_ns. It scores only the first timed pass. It reports nearest-rank p50, p95 and p99 in microseconds across all timed calls. The default 30 passes produce 1,080 calls. Timing excludes imports, warmup, scoring and reporting. Disable output caches for inference measurements. Repeated short inputs can favor caching.

The local results.json records both baseline runs. Timer overhead can dominate these tiny calls. Use the same machine and settings for model comparisons.
