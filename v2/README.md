# Eloq 0.2

This local English editor takes a transcript and a number from 0 to 1. It returns plain text. The package includes all weights. It runs offline after dependency installation. It does not require PyTorch, audio, Murmur history or a GPU.

## Run it

From the project root, install Eloq in a Python 3.11 or newer environment.

```sh
python -m pip install .
eloq --style 1 "hi sam can you send me the report by friday thanks joe"
```

```python
from eloq import polish

print(polish("hi sam can you send me the report by friday thanks joe", 1.0))
```

The editor returns

> Hello Sam,
>
> Could you please send me the report by Friday?
>
> Thank you,<br>
> Joe

For a native application, keep one `eloq --jsonl` process open. Write one UTF-8 JSON object per line, then read one result line. This avoids paying for interpreter startup and loading weights on every utterance. Warm the process with a short unpunctuated request that includes a discourse marker. The first call can take substantially longer than the latency tables show. This delivery does not modify the Murmur application.

```json
{"text":"um do not charge me more than twenty dollars and eight cents","style":0.5}
{"text":"Do not charge me more than $20.08."}
```

The first line shows a request and the second shows its response. The default style is 0.5. A malformed input returns an error object. Each call has no conversation history. The process caches word encodings in memory.

## Language packs

The runtime includes US English (`en`, `en-US`). Install the Spanish preview once during setup. The 0.2.0 release predates this API.

```python
from eloq import install_language, polish

install_language("es")  # Download and verify once during setup.
print(polish("me puedes enviar el informe mañana", language="es-CO"))
# ¿Me puedes enviar el informe mañana?
```

Run `eloq --install-language es` from the CLI. Use `eloq --language es --jsonl` to set Spanish as the process default. Each request can override the default for that line.

```json
{"text":"cuánto cuesta el envío","language":"es"}
{"text":"¿Cuánto cuesta el envío?"}
```

Regional codes such as `es-CO`, `es-MX`, and `es-419` share the same rules. Select the language explicitly. Missing or invalid packs and unsupported codes raise `LanguageError` in Python and return an error for that JSON line. Editing never downloads a pack or falls back to English.

The installer verifies the SHA-256 digest before replacing a pack in `~/.eloq/packs`. Set `ELOQ_PACK_DIR` to use another directory. For offline deployment, install with the same runtime version on a connected machine, then copy that directory with the filenames intact.

If you installed the earlier rules preview, rerun `eloq --install-language es` after updating the runtime. The new ZIP includes Spanish ONNX weights, a vocabulary, rules, and credits. At style 0.25 or higher, Eloq removes selected leading hesitations and uses the model to identify likely fillers and repetitions. Lower styles skip deletion. Rules capitalize unpunctuated utterances and add paired question marks for recognized openings.

Spanish skips multiline input, protected literals, and sentences with terminal punctuation. It can misread ambiguous questions or intentional repetition. It does not restore missing accents, convert spoken numbers, apply formality rewrites, or run the English models. See the [Spanish evaluation](../packs/README.md). The measurements below cover English only.

## Custom vocabulary

Pass a list of preferred spellings or a dictionary that maps transcript phrases to replacements. Python defaults to style 0.5.

```python
polish("i use open ai and github", vocabulary=["OpenAI", "GitHub"])
# I use OpenAI and GitHub.

polish("call shawn", 0.5, vocabulary={"shawn": "Sean"})
# Call Sean.
```

Lists match the spelling you provide and spaces at capitalization changes, such as “open ai” for “OpenAI.” For other mishearings, add each variant as a dictionary key. Eloq uses transcript text alone. It does not guess which homophone you intended. For example, map “call shawn” to “Call Sean” to limit that correction to a specific phrase.

Eloq ignores case and repeated spaces, matches whole words or phrases, and picks the longest match at each position. It preserves replacement spelling and applies corrections once, before cleanup. It skips protected text such as email addresses, URLs, double-quoted text, and inline code. Use nonempty, single-line strings without tabs.

For the CLI, save either JSON form in a UTF-8 file such as `terms.json`.

```json
{"a lock":"Eloq","shawn":"Sean"}
```

```sh
eloq --vocabulary terms.json "um send a lock to shawn on friday"
```

With `eloq --jsonl --vocabulary terms.json`, each request can override the file for that line. Use an empty list to disable the file for one request. Omit the field to use the file again.

```json
{"text":"Call Shawn.","vocabulary":{"shawn":"Shaun"}}
{"text":"Call Shaun."}
```

## How it works

- A residual convolutional network learns word deletion from the English Fleet training split. Its features include repetition distances, original case and punctuation. The training pipeline tests 256 reversible changes across 64 channels. It selects by validation F1 while limiting precision and recall losses to half a percentage point each. The selected intervention removed channel 2's contribution. F1 moved from 80.25% to 80.41% on validation. See the [complete sweep](disfluency.sweep.json).
- A second convolutional network learns punctuation and capitalization from Smol-rewrite training prose. We extracted 142,988 lines, reserved 3,000 for development and trained six epochs. The model uses four dilated layers and 22,000 vocabulary entries. A local context table uses the same training partition to resolve a restricted vocabulary of confusions. The table requires agreement from at least two contexts. Separate rules cover high-confidence repairs.
- The editor combines these signals with the pretrained Edge-Punct-Casing CNN-BiLSTM. It uses two ONNX CPU threads and parallel windows with six words of overlap on each side for longer inputs. We kept the pretrained weights unchanged. See [credits and terms](NOTICE.md).
- The renderer preserves existing addresses and technical literals, cleans repetitions, parses spoken values, and formats supported corrections, questions, greetings and lists. The output policy limits the words the deletion model can remove. The model's standalone 84.11% Fleet deletion F1 therefore measures a component. Use the end-to-end results for product decisions.
- Style changes thresholds and rewrite rules. At 0, the editor favors casual wording. At 0.5 it adds standard punctuation and expands common speech shortcuts. At 1 it uses polite requests, expands contractions and formats greetings and sign-offs when it recognizes them. Some neighboring style values produce identical output. The model cannot reliably reconstruct missing information or rewrite an arbitrary essay.

## Validation and reproducibility

The 0.2 wheel occupies 6.41 MB before installation. The three ONNX graphs total 11.71 MB. NumPy, ONNX Runtime, vocabularies and working memory add to the footprint.

| Development measure | Original pilot | Version 0.2 |
|---|---:|---:|
| Kanso formatting | 306/1,200 | 854/1,200 |
| Kanso clean text retained | 300/300 | 300/300 |
| Kanso facts | 96/250 | 250/250 |
| Fleet English full-string match | 80/402 | 81/402 |
| Dictation Cleanup v3 | 99/340 | 170/340 |
| Local regression examples | 17/36 | 31/36 |
| Barali full-string match | 152/374 | 187/374 |
| Murmur character edits to reference at 0.5 | 325 | 303 |

On [Kanso](https://huggingface.co/datasets/BuilderHelm/Kanso-Dictation-Bench-v1), the publisher's Satori 1.0 outputs matched 835 formatting cases. On [Barali](https://github.com/AbhishekBarali/dictation-cleanup-dataset) the published Flow outputs matched 254 cases and Qwen3.5-9B matched 208. We inspected both sets and adjusted the editor. Our first Barali run scored only 120 before we improved preservation. The final version still changed 12 of 184 already-correct Barali inputs. Strict matching also penalizes valid alternatives.

Across 2,800 Koedesk English transcripts, 24 improved in word distance, three worsened and the rest tied. Word errors fell from 2,401 to 2,355. In the severe group, only two of 23 improved. At 0.5, the editor brought 11 of 20 reviewed Murmur inputs closer to their references and tied on nine. It reproduced one exactly and left all 20 clean inputs unchanged. At 1, five outputs moved farther from those same references. They do not provide matched formal targets.

| Uncased input at 0.5 | Median | p95 | p99 |
|---|---:|---:|---:|
| 8 words | 1.15 ms | 1.39 ms | 1.51 ms |
| 32 words | 3.14 ms | 5.23 ms | 5.97 ms |
| 128 words | 9.93 ms | 11.02 ms | 11.80 ms |

The [results](results.json) include public development sets, speech recognition stress tests, latency measurements and optional local aggregate metrics. The [Barali comparison](heldout.json) uses strict text equality and character distance. The [component test](disfluency.results.json) uses deletion threshold 0.5 before guard rules.

Run these commands in the project environment. Use the training commands only when rebuilding weights. They overwrite trained artifacts. The model files must remain beside the package code for inference.

```powershell
.venv\Scripts\python.exe -m pilot.data
.venv\Scripts\python.exe -m v2.lexicon
.venv\Scripts\python.exe -m v2.train_prose
.venv\Scripts\python.exe -m v2.disfluency_train
.venv\Scripts\python.exe -m v2.disfluency_test
.venv\Scripts\python.exe -m unittest v2.test_editor v2.test_values v2.test_language pilot.test_editor pilot.test_normalize
.venv\Scripts\python.exe bench/test_run.py
.venv\Scripts\python.exe -m v2.heldout
.venv\Scripts\python.exe -m v2.evaluate --full
uv build --wheel
```

Use the [pilot setup](../pilot/README.md) for research dependencies. Add `--murmur` to the evaluation command only on the original machine with the reviewed local hash manifest and history. The package excludes transcripts, manifests, benchmark cases, test predictions, training files and research tools.

Each latency cell reports warm p50, p95 and p99 in milliseconds. The harness times 600 batch-one edits per length and style using shuffled slices of Fleet validation speech. The uncased row uses style 0.5 after removing basic punctuation and lowercasing. This row better reflects the full processing cost because the editor can skip already formatted passages. The measurements exclude recognition, process startup, IPC and insertion. Background load affects the tail. We used a Windows Ryzen 7 5700G and ONNX Runtime 1.23.2.

We inspected public benchmark errors during development. Kanso uses some source material from the Smol-rewrite test split. We trained on its training split. Related text styles may favor this model. The Barali comparison also informed preservation fixes, so the final outcome there is a development measurement. Competitor scores use published outputs. We did not benchmark their CPU latency. The 20 reviewed Murmur pairs never entered training or checkpoint selection. They represent one user, and their existing cleanup style may differ from the requested register.

## Limits

Use a reviewable text field with undo. Verify names, amounts, dates, corrections and negation before sending. The US English parser leaves some ambiguous forms unchanged and can misinterpret others. A spoken address can accidentally match ordinary prose. Protect confidential inputs at the host application boundary. The editor passes through multiline text and many non-English or already formatted passages. It takes a conservative path for long, already punctuated text and can miss corrections. A long unpunctuated message can gain extra sentence breaks at window boundaries. Labeled lists, style changes and self-corrections use rules and cover only a subset of requests.
