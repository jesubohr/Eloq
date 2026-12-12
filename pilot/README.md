# Run the CPU pilot

Use Python 3.12 from the project root. The existing Windows environment already contains the dependencies. The default inference path uses NumPy and ONNX Runtime. It loads the session on first use and reuses it. It needs no network connection or PyTorch installation.

```powershell
.venv\Scripts\python.exe -c "from pilot.runtime import polish; print(polish('um pay twenty five dollars and five cents', 0.5))"
.venv\Scripts\python.exe bench/run.py --model pilot.runtime:polish --failures
.venv\Scripts\python.exe -m unittest pilot.test_editor pilot.test_normalize
.venv\Scripts\python.exe bench/test_run.py
```

For a new Windows checkout, run `uv venv --python 3.12 .venv` and `uv pip install numpy==2.3.5 onnxruntime==1.23.2` first. The inference files are [runtime.py](runtime.py), [features.py](features.py), [render.py](render.py), [normalize.py](normalize.py), [tiny.onnx](tiny.onnx) and [vocab.json](vocab.json). Keep the vocabulary with its graph.

```python
from pilot.runtime import polish

text = "um we can't confirm the order yet"
for style in (0.0, 0.5, 1.0):
    print(polish(text, style))
```

The pilot returns “We can't confirm the order yet”, “We can't confirm the order yet.” and “We cannot confirm the order yet.” Style tunes deletion thresholds, punctuation and a short expansion list. The neural model receives word features only. It has no learned formality control. It bypasses multiline text and repeated whitespace. Its numeric parser covers limited English amounts through 99, percentages, times and month/day forms. The model can still change meaning, remove useful words or leave errors. Do not use it to automatically submit messages.

## Reproduce training and evaluation

The commands below install the research dependencies in the project environment. They retrieve public datasets and published predictions into the ignored cache. Training and export overwrite the local checkpoints and reports. The [catalog](../DATASETS.md) credits the data providers. [data.py](data.py) and [stress.py](stress.py) pin the dataset revisions.

```powershell
uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install onnx==1.19.1 pyarrow==22.0.0 rapidfuzz==3.14.3
.venv\Scripts\python.exe -m pilot.data
.venv\Scripts\python.exe -m pilot.train
.venv\Scripts\python.exe -m pilot.optimize
.venv\Scripts\python.exe -m pilot.evaluate
.venv\Scripts\python.exe -m pilot.coverage
.venv\Scripts\python.exe -m pilot.stress
.venv\Scripts\python.exe -m pilot.startup
```

The pilot uses seed 42, three CPU training threads, 96 examples per batch, AdamW at 0.004, a 24-dimensional embedding and three convolutions of width 48. It selects the lowest average validation batch loss. Short-window repetition features supplement the convolutional context. Fleet supplies deletion and punctuation tags. We derive v3 tags only where source and target align through copying or deletion after stripping basic punctuation and case. This selection limits what the pilot learns. The training set contains no Kanso or Koedesk examples by design.

## Read the artifacts

- [Quality and latency](results.json) records case-sensitive exact matches after collapsing whitespace. Originally exact means copying matched the target. Repaired means an edit reached an exact match. Damaged means an originally exact row lost its match. Neither measure detects every semantic change. Fleet B contains two inputs also found in the training set after case and whitespace normalization. The two other Fleet slices and the two public formatting tests have zero such matches. The check does not exclude related templates.
- The rules ablation in [render.py](render.py) uses a fixed filler list, basic case and question rules and the same number parser. The [36-case smoke suite](../bench/README.md) uses a simpler leading-filler baseline. The [smoke report](smoke.json) lists failures. Treat both suites as diagnostics.
- [Runtime comparison](runtimes.json) times five shuffled passes over 200 sampled inputs per length after 20 warmups. Each sample concatenates and trims Fleet validation text. It measures batch one with one inference thread. The graph comparison uses the same inputs and rendering code. INT8 quantizes convolutions and matrix multiplication with 256 calibration rows from training. Embeddings remain floating point. The training checkpoint contains its vocabulary. Both ONNX graph sizes exclude the separate vocabulary file.
- [Process startup](startup.json) includes interpreter exit and may benefit from the OS file cache. [Coverage](coverage.json) tests a relaxed subsequence condition with words in original order. [Recognition stress](stress.json) reports corpus word edit counts using lowercased word tokens with internal apostrophes. This local normalization differs from the publisher's official scoring. Read the scores by engine and initial error band. They refer to the same utterances and cannot be added across groups.
- [Evaluation code](evaluate.py) scores ONNX output at 0.5. The deletion diagnostic uses PyTorch on unnormalized Fleet tokens to preserve the source alignment. It evaluates the model plus deletion rules in isolation. The end-to-end editor runs number normalization before tagging.

Use the first run for setup. Repeat latency runs under stable load before comparing small changes. The local measurements use a Ryzen 7 5700G, Windows 10, Python 3.12.13, PyTorch 2.9.1 CPU and ONNX Runtime 1.23.2.

## Live weight experiment

Run `python -m pilot.intervene` inside the research environment. The script caches validation activations immediately before the output layer, then temporarily scales one column of that layer at a time. It restores the original column after each trial. This measures the effect of changing a channel's influence across both prediction tasks. Activation frequency alone cannot identify useful channels.

We tested 48 channel removals and 54 other scales on 10,335 validation tokens. The lowest validation loss came from zeroing channel 9, which activated on 6.38% of tokens. Validation loss fell from 0.40509 to 0.39866, but test loss rose from 0.43055 to 0.43375. Fleet deletion F1 fell from 58.47% to 47.77% across all English test parts. We kept the original model. [Trial results](interventions.json) record each change. The experiment writes a separate candidate checkpoint and leaves the ONNX runtime unchanged.

For the next trial, require validation deletion precision and recall as well as punctuation accuracy to stay within preset limits. Measure several data slices and vary the seed. Freeze the candidate before opening a fresh test split. The existing test results now serve as diagnostics.

## Private Murmur evaluation

We screened 291 saved entries. We focused on complete English outputs with 15–45 words, enabled cleanup, sentence punctuation and substantial overlap with the raw input. We manually compared candidate pairs and chose 20 that read naturally and preserved the apparent intent. We excluded fragments, questionable substitutions and ambiguous names. These are selected text references, not audio-verified or individually user-approved transcripts. They favor shorter technical requests and do not represent all Murmur use.

Run `python -m pilot.murmur` on the original machine after the intervention run. A local, ignored manifest holds hashes of the reviewed pairs. The evaluator reads history without modifying it and refuses to silently replace missing entries. It sends no transcripts to external services. Neither training nor weight selection uses these examples.

At style 0.5 both checkpoints returned identical strings on all 20 raw inputs. Compared with copying, the original reduced total character edits to the references from 356 to 325 and case-insensitive word edits from 87 to 79. It moved 14 closer by character distance, tied on six and matched one exactly. Feeding the cleaned text back through the model preserved all 20. Distance measures similarity to one saved rewrite and cannot establish semantic correctness. See [aggregate results](murmur-results.json).
