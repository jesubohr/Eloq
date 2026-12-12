# Eloq pilot and original research plan

**Build a small editor that copies most of the transcript and spends extra computation only on difficult phrases.** The pilot establishes a useful speed budget. It also shows that a deletion model alone misses most serious recognition errors. Spend the next training cycle on context, typed values and corrections before shrinking the model further.

[Reproduce the pilot](pilot/README.md) · [Model research](RESEARCH.md) · [Data catalog](DATASETS.md) · [Run the benchmark](bench/README.md)

## What the first experiment established

I trained a 125,167-parameter English convolutional tagger on 8,773 examples. It predicts deletion and punctuation in one pass. Code handles casing, a few contractions, and a limited set of spoken numbers. I selected epoch 4 of 12 by validation loss. The default ONNX graph and vocabulary together occupy 573,605 bytes. The runtime and its working memory add to that size.

On this Windows machine with a Ryzen 7 5700G, one CPU inference thread and batch size one, I timed 1,000 complete warm edits at each length. The inputs combine and trim validation transcripts to a fixed word count. Timings include text processing and output assembly. They exclude audio recognition, application insertion and startup.

| Input | Median | p95 | p99 |
|---|---:|---:|---:|
| 8 words | 0.111 ms | 0.128 ms | 0.153 ms |
| 32 words | 0.245 ms | 0.273 ms | 0.304 ms |
| 128 words | 0.783 ms | 0.829 ms | 0.860 ms |

A fresh Python process took a median **304 ms** across ten runs, including imports, one edit and exit. Keep the model resident. In a separate [runtime comparison](pilot/runtimes.json), 32-word p95 fell from 0.548 ms with PyTorch to 0.277 ms with FP32 ONNX. Partial INT8 reached 0.272 ms and changed one of 730 validation outputs. FP32 matched all 730 and remains the default. One machine and small differences between runs cannot establish a speed record.

### How much editing works today

I rescored the [Kanso Dictation Bench v1](https://huggingface.co/datasets/BuilderHelm/Kanso-Dictation-Bench-v1) outputs by ID, including the publisher's saved model responses. Exact match ignores whitespace differences and counts punctuation and case. Kanso uses synthetic examples and one reference per case. Its preservation track tests a different skill from its formatting track. I did not run competing models on this CPU.

| Editor | Formatting matches out of 1,200 | Clean inputs retained out of 300 |
|---|---:|---:|
| Rules with numeric formatting | 298 (24.8%) | 300 |
| Pilot without numeric formatting | 210 (17.5%) | 300 |
| **Pilot with numeric formatting** | **306 (25.5%)** | **300** |
| Qwen3-1.7B | 265 (22.1%) | 280 |
| Qwen3-4B-Instruct-2507 | 555 (46.3%) | 270 |
| Kanso Koi 1.0 | 768 (64.0%) | 295 |
| Kanso Satori 1.0 | 835 (69.6%) | 296 |

The numeric renderer added 96 exact matches. The hybrid beat the standalone rules by only eight. It scored zero exact matches on 200 heavy restarts and 150 run-ons. A [word-order check](pilot/coverage.json) found that 1,046 of 1,200 target word sequences occur in the normalized input in order if we allow arbitrary deletions and ignore punctuation and case. This measures what an ideal selector could attempt. It does not measure whether it can infer the right edits. It gives us a reason to improve span selection before paying for full sentence generation.

- **Real disfluency.** On [Fleet](https://huggingface.co/datasets/Lucasgitguy-co/fleet-clean-tags) part A, the deletion policy found 165 of 305 marked words and proposed 178 deletions. That gives 92.7% precision, 54.1% recall and 68.3% F1. It matched 41 of 231 full references versus 30 for copying. This source has one speaker and can retain ASR mistakes.
- **Recognition damage.** On [Koedesk](https://huggingface.co/datasets/koedesk/stt-bench), 14 engines transcribed the same 200 English FLEURS utterances. Of 2,800 outputs, four improved, one worsened and 2,795 had the same word error count. Total errors moved from 2,401 to 2,399 over 59,332 reference words. None of the 23 inputs above 30% initial word error rate improved. This small read-speech subset gives little evidence about severe errors in spontaneous speech.
- **Broader editing.** The pilot matched 99 of 340 [Dictation Cleanup v3](https://huggingface.co/datasets/hasanchadaram/dictation-cleanup) test targets and 17 of 36 [local cases](pilot/smoke.json). I used local failures to protect repeated digits and meaningful repetitions, so treat these as regression tests. The pilot keeps the two zeros in a spoken PIN but still leaves them as words. It does not yet understand general spoken addresses, repair arbitrary words, or compose formal paragraphs.

## Product contract

Expose one local function, `polish(raw_text, style) -> str`. Accept Unicode and a finite style from 0 through 1. Return plain text. Start with US English as an explicit first experiment. Package locale rules with each future model so the function keeps two inputs. Keep the editor independent of the recognizer and the host app. Treat questions and instructions as content. Never answer a question or carry out a command inside a transcript.

The following targets illustrate the planned style range. Only limited style rules work in the pilot.

> um i i can't approve the quote yet can you send me the breakdown by friday

| Style | Desired output |
|---|---|
| 0.0 | I can't approve the quote yet. Can you send me the breakdown by Friday? |
| 0.5 | I can't approve the quote yet. Could you send me the breakdown by Friday? |
| 1.0 | I cannot approve the quote yet. Could you please send me the cost breakdown by Friday? |

Use the same evidence threshold for a name, amount or deadline at every style. Raise the allowance for phrasing, sentence boundaries and paragraph structure as style rises. Preserve uncertainty, quoted speech, emphasis and the difference between a request and a commitment. Do not invent recipients, signatures, reasons, apologies or deadlines. If a style change needs extra context, keep the original meaning and use a lighter edit.

## Architecture to test next

1. **Keep source offsets.** Tokenize once. Preserve whitespace runs, mixed-case identifiers, existing URLs, code, account numbers and abbreviations. Separate existing literals from spoken candidates. Keep the original bytes available to rebuild untouched spans.
2. **Predict edits in parallel.** Compare the existing 11-word receptive field with a 4-layer, width-192 bidirectional encoder, 4 attention heads, a 16k subword vocabulary and width-768 feed-forward layers. This is roughly 5M parameters before heads. Benchmark a width-256, 6-layer variant only if the smaller encoder misses contextual cases. Share features across deletion spans, boundaries, punctuation, casing, entity classes, repair cues and edit confidence. Use a separate confidence threshold per task.
3. **Render values deterministically.** Follow the [tagger plus grammar design](https://arxiv.org/abs/2211.03721). Parse only tagged spans into exact decimal values, units, date components or character streams. Verify a round trip before replacement. Keep leading zeros and URL path case. Test “two pounds of flour” against “costs two pounds,” “at noon” against an email address, and “period of time” against a punctuation command. Defer ambiguous dates, currencies and partial spellings.
4. **Repair the smallest supported span.** Learn common ASR confusions from aligned top transcripts and verbatim references. Retrieve a few candidates from observed confusions, phonetic neighbors, spelling and a masked word predictor. Score each in both directions with the unchanged span included. Train on paired contexts such as “brake lights” and “break even.” Require a margin over copying and the runner-up. Resolve “Tuesday, sorry, Thursday” as a repair only when the cue and scope agree. Keep “Tuesday or Thursday.”
5. **Add controlled rewriting.** Feed the scalar to each block through a learned projection of the style value. Train several targets for the same source. Predict short insertions, substitutions and boundaries with a second parallel pass inspired by [FELIX](https://aclanthology.org/2020.findings-emnlp.111/). Compare this with a distilled 20–40M encoder-decoder on flagged clauses only. Let validation determine the routing threshold. Measure total p95, p99 and slow-path frequency for each level. Keep a single-pass variant in the comparison.
6. **Verify and select.** Reject conflicting edits. Check digit sequences, units, names, negation, modal verbs, speakers and quoted content against the input after accounting for explicit corrections. Revert the affected span on a failed check. For unsupported languages or low-confidence passages, preserve the source. Split long text at stable clause boundaries with overlap and deduplicate by source offset. Integrate through a resident local library, with undo and one atomic insertion in the host.

## Training and data acquisition

- **Freeze the evaluation set first.** Start with 1,000 consented, unscripted dictations from at least 50 speakers. Include chat, email, notes, search, support and technical text. Decode the same audio with several engines of different quality. Record the verbatim reference and the intended written text separately. Hold out speakers, sessions, source documents, near duplicates, synthetic templates and one entire recognizer. Keep the public tests as development diagnostics now that we have inspected them.
- **Teach different tasks with different labels.** Start with Fleet and Barali for deletion and identity, v3 for formatting, LibriSpeech-PC for sentence boundaries, Disfl-QA for repairs and permitted top-1 HyPoradise pairs for ASR recovery. Check terms per source in the [catalog](DATASETS.md). Never train on Kanso or Koedesk evaluation rows. Include good input and ambiguous examples where copying wins.
- **Create the missing style data.** Begin with 5,000 licensed or volunteered messages, each with casual, balanced and formal rewrites. Generate extra intermediate levels on a subset. Ask an offline teacher for direct edits and source alignments. Reject unsupported facts and shuffled people, amounts or negations. Have two reviewers rate a stratified sample independently and resolve disagreements. Distill accepted edits into the small model. Test style values the model never saw during training.
- **Generate realistic noise.** Work backward from approved targets. Verbalize structured spans, add restarts, then inject confusions sampled from real ASR alignments. For a separate subset, use multiple voices, microphones, room noise and recognizers. Keep all variants of one message together. Compare synthetic-only, real-only and mixed training. Hold the number of updates constant.
- **Delay broad scraping.** The catalog already supports the first experiments. Social posts provide register examples but lack aligned recognition errors and accepted edits. If a gap persists, build a source-specific importer for permitted exports and opt-in contributions. Track source ID, rights, removal key, language, parent message, split and transformation history. Redact identifying details before teacher processing. Never record passwords, unrelated app text or clipboard history.

## Decision gates

These are proposed release targets. The current pilot meets only part of them.

| Gate | Test and decision |
|---|---|
| Integrity | In at least 3,000 independent high-risk cases, require zero unapproved changes to protected facts. With zero events the approximate one-sided 95% upper bound is 0.1%. Require at least 99.5% clean preservation on a separate representative set. |
| Formatting | Beat 835 of 1,200 on the current public comparison and preserve at least 296 of 300. Confirm superiority on fresh dictation with blinded human review. Report typed-value exact accuracy and false conversions by class. |
| Noisy ASR | Measure word errors against verbatim text before stylistic rewriting. Report repairs and damage separately by engine and initial error bands of zero, up to 10%, 10–30% and over 30%. Require a positive net gain in the severe band with a paired confidence interval excluding zero. Include at least 500 distinct severe utterances. |
| Style | Score the same messages at 0, 0.25, 0.5, 0.75 and 1. Have reviewers rank formality, meaning, naturalness and readiness to paste. Target at least 90% correctly ordered endpoint pairs. Track edit distance to the text users actually accept. |
| Speed | Target warm p95 below 5 ms for 32 words and 15 ms for 128 at 0.5. Target below 30 ms for 32 words at 1.0, including fallback calls. Set a 15 MB core model budget and measure runtime memory separately. Test a low-power laptop, this desktop and an ARM laptop with ASR resident. |
| Comparison | Freeze prompts, versions, thread counts, power settings and hardware. Compare rules, the pilot, a compact edit tagger, BitVoice, Kanso, Qwen and at least one strong hosted model. Measure time to complete text. Report network time separately. Use paired bootstrap intervals clustered by speaker or source. Claim a lead only over systems tested under the stated conditions. |

## Order of work

1. **Recover missing edits.** Expand the renderer to emails, URLs, IDs and full dates. Train span-level restart and boundary heads. Measure gains separately against the rules baseline and preserve the regression suite.
2. **Prove contextual repair.** Compare the 5M encoder with copy, confusion lookup and a stronger teacher on real noisy top-1 transcripts. Separate cases a reviewer can resolve from text alone from cases where several meanings remain plausible. Report coverage versus damage at every threshold.
3. **Prove formality control.** Run the matched style experiment. Keep the extra rewrite stage only if it wins blind preference with no integrity regression. Quantize after the quality comparison.
4. **Measure the full product.** Benchmark first use, steady state, peak memory and actual time from the ASR final event to text insertion. Test long inputs, empty dictation, Unicode, undo and repeated edits. Publish failures alongside every claimed improvement.
