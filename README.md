<p align="center">
  <img src="eloq.svg" width="84" alt="">
</p>

<h1 align="center">Eloq</h1>
<p align="center"><strong>Speak naturally. Paste clean text.</strong></p>
<p align="center">US English &nbsp; &middot; &nbsp; Works offline &nbsp; &middot; &nbsp; No GPU required</p>
<p align="center"><a href="#try-it">Try it</a> &nbsp; &middot; &nbsp; <a href="#how-it-works">How it works</a> &nbsp; &middot; &nbsp; <a href="#results">Results</a> &nbsp; &middot; &nbsp; <a href="v2/README.md">Integration guide</a></p>

---

Eloq cleans up the text your speech recognizer gives you. It removes hesitations and false starts, adds punctuation, and turns spoken dates, amounts, and addresses into writing you can paste into any app.

| What you dictated | What Eloq returns |
| :--- | :--- |
| um we should we should meet on monday at nine thirty am | We should meet on Monday at 9:30 AM. |
| please send the invoice for twenty five dollars and five cents to ana at example dot com | Please send the invoice for $25.05 to ana@example.com. |
| please send it to John on friday no monday | Please send it to John on Monday. |

### From a quick message to an email

Give Eloq a little more room to edit and it can format a greeting, request, and sign-off in one pass.

**You say**

> hi sam can you send me the report by friday thanks joe

**Eloq writes at style 1.0**

> Hello Sam,
>
> Could you please send me the report by Friday?
>
> Thank you,<br>
> Joe

The style control runs from **0** for light cleanup through **0.5** for everyday writing to **1** for formal phrasing. Start at 0.5. Move it up when you want more structure or down to keep more of your spoken style.

## Try it

Download the code and model weights from [Releases](https://github.com/jesubohr/Eloq/releases/latest). The wheel includes everything needed for inference. The [download guide](RELEASING.md) gives AI agents stable asset URLs, checksums, and app integration steps.

With Python 3.11 or newer, run these commands from a local copy of this repository.

```sh
python -m pip install .
eloq --style 0.5 "um we should we should meet on monday at nine thirty am"
```

Or call Eloq directly from your app.

```python
from eloq import polish

text = polish("um can you send me the report by friday", 1.0)
print(text)  # Could you please send me the report by Friday?
```

### Spanish preview

Install this branch with `python -m pip install .` first. The published 0.2.0 wheel supports English only.

```sh
eloq --install-language es
eloq --language es "cuánto cuesta el envío"
# ¿Cuánto cuesta el envío?
```

Use `polish(text, language="es")` in Python. The optional pack combines a Spanish neural model for hesitations and repetitions with rules for sentence formatting. English remains the default. See [language packs](v2/README.md#language-packs) and [Spanish evaluation results](packs/README.md).

### Custom vocabulary

Give Eloq a list of preferred spellings or map common transcription errors to the words you meant.

```python
polish("i use open ai and github", vocabulary=["OpenAI", "GitHub"])
# I use OpenAI and GitHub.

polish("um send a lock to shawn on friday", vocabulary={"a lock": "Eloq", "shawn": "Sean"})
# Send Eloq to Sean on Friday.
```

Eloq applies each mapping wherever the phrase matches. Use a longer phrase when a word has several meanings. The [integration guide](v2/README.md#custom-vocabulary) covers matching, JSON files, and per-request vocabulary.

The package includes the model weights. After installation, Eloq processes text locally without an API key. It accepts text from any recognizer and returns a string. Your app handles audio capture and insertion.

For repeated dictation, import Eloq once or run `eloq --jsonl` as a persistent process. The [integration guide](v2/README.md) covers the request format and examples.

## How it works

Eloq keeps most of the original words. That lets it spend time deciding where to edit instead of generating the entire message one word at a time.

1. **Protect existing text.** Eloq recognizes addresses, code, and quoted spans. It takes a conservative path for text that already has sentence structure.
2. **Find speech artifacts.** We trained a small network on English [Fleet Clean Tags](https://huggingface.co/datasets/Lucasgitguy-co/fleet-clean-tags) examples. It uses nearby words and repetition patterns to help distinguish a restart from intentional emphasis.
3. **Recover sentence structure.** We trained a second network on 139,988 lines from the [Smol-rewrite](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) training split. Eloq combines its predictions with [Edge-Punct-Casing](https://huggingface.co/frankyoujian/Edge-Punct-Casing) for punctuation and capitalization.
4. **Apply the requested style.** A context table and rules handle selected word confusions, spoken values, corrections, lists, and email layout. The style setting changes edit thresholds and phrasing rules.

We also tested 256 reversible weight changes across 64 channels in the deletion model. We kept a change only if it improved validation F1 while limiting losses in precision and recall. The [selected change](v2/disfluency.sweep.json) raised validation F1 from 80.25% to 80.41%.

## Results

### Speed on a desktop CPU

We timed 600 edits at each length on an AMD Ryzen 7 5700G using lowercase transcripts without basic punctuation, style 0.5, and a warm model. The measurements include text processing and rendering. They exclude startup, speech recognition, and pasting.

| Input | Median | 95th percentile |
| ---: | ---: | ---: |
| 8 words | 1.15 ms | 1.39 ms |
| 32 words | 3.14 ms | 5.23 ms |
| 128 words | 9.93 ms | 11.02 ms |

### Editing quality

| Development set | First pilot | Eloq 0.2 |
| :--- | ---: | ---: |
| Kanso formatting | 306 / 1,200 | **854 / 1,200** |
| Kanso clean text preserved | 300 / 300 | **300 / 300** |
| Dictation Cleanup v3 | 99 / 340 | **170 / 340** |
| Barali dictation | 152 / 374 | **187 / 374** |

These scores count exact matches. Kanso ignores whitespace differences. We used errors from these sets to improve Eloq, so the numbers describe development progress. Other valid phrasings can miss an exact match.

**Where it still struggles.** Eloq matched all 250 Kanso number and date examples, but only 55 of 150 run-on sentences. In a separate check of 23 severely mistranscribed inputs, it reduced word errors on two. Review names, amounts, and negations before sending anything important.

[Full measurements](v2/results.json) &middot; [Barali comparison](v2/heldout.json) &middot; [Training and test instructions](v2/README.md#validation-and-reproducibility)

## Project notes

- [Original pilot](PILOT.md) documents the first model and the decisions behind the current design.
- [Research](RESEARCH.md) compares editing methods and related models.
- [Dataset catalog](DATASETS.md) covers training sources, evaluation sets, and access terms.
- [Credits and licenses](v2/NOTICE.md) identifies the third-party weights and data used in Eloq.
