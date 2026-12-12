# CPU cleanup after speech recognition

December 11, 2026

## Decision

Start with the recognizer's final text and preserve it by default. Compare the pilot with two small BitVoice models in the next same-CPU trial. Use English dictation as the first test case. Keep the public interface to raw text and style. Evaluate optional vocabulary only as a later experiment. Assume no audio, confidence scores, timestamps, or alternative transcripts.

The strongest reason to limit edits comes from a [2026 repair and damage study](https://arxiv.org/abs/2610.30385). When Gemini 2.5 Flash revised its own draft using text alone, it broke 13% to 32% of previously correct transcripts across the reported conditions. Audio plus a different prompt reduced that range to 1% to 3%. The authors saw different behavior with Voxtral. This preprint identifies a failure mode. It cannot predict the damage rate of a small CPU model or isolate the effect of audio.

**Evidence status.** Authors and vendors report all results below. I checked the BitVoice repository revision and filenames through the model registry. The project plan reports our local pilot separately. The sources use different tasks and scoring rules, so they establish no common leaderboard.

## Direct competitors and downloadable models

| System | What the authors ship or document | What to test |
|---|---|---|
| [BitVoice](https://huggingface.co/dhanr4j/bitvoice-dictation) | The app's on-device cleanup models include Apache-2.0 SmolLM2 360M at 234 MB in Q3_K_M and Qwen3 0.6B at 396 MB in Q4_K_M. The card reports scores of 0.97 and 0.99 on 30 curated cases. Both resisted all injection attempts in that set. | Test both on identical transcripts. The authors report that an experimental 135M model resisted only about 49% of held-out attacks. Their larger evaluation includes 300 injections and 200 benign sentences. The curated score measures neither word accuracy nor CPU speed. |
| [Mumble Cleanup](https://huggingface.co/adikuma/mumble-cleanup) | The author fine-tuned Qwen2.5 0.5B with LoRA on synthetic English pairs and supplies FP32 and dynamic INT8 ONNX exports. The card reports roughly fourfold file compression. | Use as an ONNX alternative. Inspect homophones, ambiguous times, and list creation. Synthetic corruption may miss real recognition errors. File compression alone gives no latency estimate. |
| [LocalScribe Flow](https://github.com/Kallbrig/localscribe-flow) | This Windows implementation connects faster-whisper to local Qwen2.5 GGUF through llama.cpp and provides deterministic cleanup if the model fails to start. | Test model absence and startup failure. Time cleanup independently of recognition. |
| [Amnis Light](https://huggingface.co/DRTR-J/amnis-light-cleanup-en-v1) | Amnis offers optional English cleanup and an instant bypass. An LLM judge found five material errors in each of two internal 100-case sets. It rated 30 and 71 outputs ready to send, respectively. | Use as a product reference only. The card limits reuse to Amnis. Its 100 ms median for 12 input words and 799 ms for 105 words used M4 Pro **Metal GPU offload**, one warm-up and five timed requests per example with caching off. |

BitVoice supplies two useful generative baselines. Download sizes exclude runtime memory. Keep the exact training prompt and model revision together. The repository also contains v2 files, so selecting by parameter count alone can change the experiment.

## Direct edit taggers and the local comparison

[Typurr](https://huggingface.co/JasonIr/typurr-edit-tagger) predicts deletion, punctuation and case in a single pass. The author reports about 150 ms with a fixed 96-token graph in tract on an unspecified CPU. Token accuracy on mostly unchanged words can hide missed edits. Compare edit precision and recall separately. [Transcript Cleanup Tiny](https://huggingface.co/arach/transcript-cleanup-tiny) uses a 4.37M-parameter BERT-Tiny encoder for deletion. Its guarded runtime matched 39 of 48 synthetic references, including 24 unchanged ones. These are close comparators for the first pass.

[BuilderHelm's Kanso benchmark](https://huggingface.co/datasets/BuilderHelm/Kanso-Dictation-Bench-v1) publishes input IDs and saved outputs for two specialist editors and two stock Qwen models. Our pilot uses those outputs to compare exact matches on the same references. The publisher ran those models on other hardware. Our CPU timing comparison covers only our own runtimes.

[FELIX](https://aclanthology.org/2020.findings-emnlp.111/) separates reordering and deletion from parallel masked insertion. Test its insertion mechanism for clauses where edit tags lack a suitable phrase. Its evaluation spans other editing tasks. [Select or Rewrite](https://arxiv.org/abs/2610.15056) separates corrections, already-correct examples and cases where no candidate is correct. We can use this training split idea for shortlists derived from text. The paper uses multiple ASR hypotheses, so we cannot transfer its accuracy claims to a single transcript.

## Methods worth implementing

### Punctuation and casing

[Horizon Labs](https://huggingface.co/Horizon-Labs/multilingual-punctuation-truecase-small) offers a 140M multilingual word tagger with a 268 MB ONNX export that quantizes embeddings. The authors stripped punctuation and case from Whisper large-v3-turbo transcripts of 6,424 FLEURS read sentences. The tagger scored 0.751 punctuation F1 across 20 languages versus Whisper's 0.672. Casing F1 across 14 languages reached 0.775 versus 0.777. Whisper led punctuation by 0.013 on average in the 11 European languages. Test the raw recognizer first. Route uncased input to a tagger and keep existing mixed-case identifiers intact.

### Inverse text normalization

[Microsoft's streaming system, Table 1](https://arxiv.org/pdf/2211.03721) uses a tagger to select spans and a weighted finite-state transducer to render each class. On an internal text set with about 6,000 utterances and 11,000 normalization instances, the 5.5 MB hybrid reached 0.82 instance F1. A 60 MB grammar with neural rescoring reached 0.83. A 6 MB sequence generator reached 0.76. Treat the hybrid as an architecture reference. The private test distribution favors normalization cases.

Use [NeMo Text Processing](https://github.com/NVIDIA/NeMo-text-processing) as the grammar baseline. [NeMo's Table 1](https://arxiv.org/pdf/2104.05055) reports 65.56% sentence accuracy on 6,955 original English examples and 73.73% after reference cleanup. Measurement accuracy changed from 26.0% to 96.1% across those versions. Freeze acceptable written variants before evaluation. If context cannot distinguish currency from weight in “two pounds,” keep the words. Preserve leading zeros in identifiers and require explicit locale information for ambiguous dates.

### Disfluencies and streaming

[Rocholl et al., Tables 3 and 4](https://www.isca-archive.org/interspeech_2021/rocholl21_interspeech.pdf) report 11 ms per sentence on a Pixel 3a for a 1.3 MiB INT8 TensorFlow Lite model with six layers of width 96. It scored 88.8 F1 on Switchboard development data and 88.4 on test data. The 3.3 MiB variant took 32 ms and scored 90.1 on development data. These figures cover detection alone. They support testing a compact deletion classifier before adding a generator.

Follow [Google's streaming work](https://research.google/blog/identifying-disfluencies-in-natural-speech/) if partial text matters. Delay uncertain decisions until more words arrive. On final text, distinguish a repair such as “Tuesday, sorry, Thursday” from emphasis such as “very very good.” Preserve “like” in “I like it.” Avoid a global filler blacklist.

### Contextual correction

[Asano et al., COLING Industry 2025](https://aclanthology.org/2025.coling-industry.32/) report 34% higher correction recall and 16% higher F1 in home improvement and cooking dialogue while maintaining precision and false positive rate. Their method draws on dialogue state and multiple ASR hypotheses. A single transcript lacks that evidence.

For one transcript, retrieve candidates from the user's explicit vocabulary by phonetic similarity and spelling distance. Score the unchanged span alongside candidates. Require a margin over both the original and the runner-up. Tune it on held-out names with distractors. Compare no vocabulary, relevant vocabulary, and unrelated vocabulary. Measure how often the system inserts a supplied name that the speaker never said.

### Controllable rewriting

[GECToR](https://aclanthology.org/2020.bea-1.16/) reports single-model F0.5 of 65.3 on CoNLL-2014 and 72.4 on BEA-2019, with up to 10 times the inference speed of its sequence baseline. These grammar benchmarks support testing edit tags but give no desktop ASR latency guarantee. [CoEdIT](https://arxiv.org/abs/2305.09857) demonstrates instruction tuning for individual and combined editing tasks. Use distinct targets for each mode.

- **Casual (0)** removes high-confidence hesitations and accidental repeats while retaining conversational phrasing. Use copying as an evaluation baseline.
- **Balanced (0.5)** permits casing, punctuation, high-confidence disfluency deletion, and unambiguous written forms. Apply vocabulary changes only when the caller supplies context.
- **Formal (1)** permits an explicit style change. Keep the source available and check names, values, negation, and commitments before accepting a result.

Represent changes as edits against source offsets. Reject overlapping edits. Protect URLs, email addresses, code, and existing identifiers. Compare numeric values and units across approved formatting changes. On truncation, an empty answer to nonempty input, or an unsupported change, return the conservative result. Treat dictated instructions as text in every mode.

## Reproducible CPU experiment

The following protocol proposes local tests. It reports no measured winner.

1. Freeze UTF-8 JSONL rows with ID, speaker group, recognizer version, raw text, optional vocabulary, mode, acceptable references, and protected spans. Split by speaker and source before generating synthetic variants. Keep real and synthetic results separate. Include already clean input, repairs, emphasis, numbers, names, technical text, and dictated commands.
2. Compare identity, whitespace cleanup alone, English NeMo ITN alone, and a combination that adds punctuation only on uncased input. Run the two BitVoice models directly on the same raw rows. Add each component separately to isolate its effect. Keep a separate rewrite test with human style ratings.
3. Fetch the exact [BitVoice snapshot](https://huggingface.co/dhanr4j/bitvoice-dictation/tree/572820f65a5a7effdd13a515baec3d3cd0112468) with the Hugging Face CLI. Record hashes and runtime versions.

```powershell
$revision = '572820f65a5a7effdd13a515baec3d3cd0112468'
hf download dhanr4j/bitvoice-dictation README.md gguf/smollm2-360m-ft-Q3_K_M.gguf gguf/qwen3-0.6b-ft.gguf --revision $revision --local-dir bitvoice
Get-FileHash bitvoice/gguf/*.gguf -Algorithm SHA256
llama-server --version
llama-server -m bitvoice/gguf/smollm2-360m-ft-Q3_K_M.gguf -ngl 0 -t 4 -tb 4 -c 4096 -np 1 --jinja
```

4. Repeat with the Qwen file. Use a CPU-only llama.cpp build and verify the backend log. Send one chat request per row with the full system prompt from the downloaded Usage section and the transcript as the user message. Disable Qwen thinking, prompt reuse, and sampling. Cap output at 512 tokens and record truncations as failures. Log the rendered template, CPU, OS, thread count, power mode, and peak resident memory.
5. Measure cold load separately. Warm up five times, then run three seeded shuffled passes over at least 100 distinct rows per length group of 1–15, 16–60, and 61–200 words. Report median and p95 time to complete output, including tokenization and validation. Repeat with ASR resident to expose memory pressure.
6. Report exact preservation on clean rows, repairs per initially wrong row, and newly damaged rows per initially correct row. Score punctuation F1, deletion precision and recall, normalization exact match by class, and name precision. Track negation reversals, changed quantities, and answered commands separately. Use paired speaker-level bootstrap intervals. Review disagreements blind to model identity.

Choose the simplest candidate that improves repair rate without exceeding the agreed damage and latency budgets. If the generator helps only on explicit rewrites, load it only for that mode.
