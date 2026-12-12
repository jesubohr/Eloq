# Datasets for local dictation cleanup

Barali and Dictation Cleanup v3 offer **5,908 candidate training pairs** before filtering. The pilot used a subset of v3 and English Fleet labels. Add Barali next. Both teach direct editing. Neither measures how people correct their own recognizer output. I found no verified public corpus here that pairs natural, unscripted dictation with both the original ASR output and the speaker's accepted final text.

The editor receives one ASR string and returns paste-ready text. Preserve meaning, tone, names, numbers, uncertainty and negation. Keep questions as questions. Apply formality changes only when the caller selects that mode.

## Spanish candidates

Start with [Fleet Clean Tags](https://huggingface.co/datasets/Lucasgitguy-co/fleet-clean-tags/tree/9640657fd31f3011106977dc1f15f9188dc53724) (CC BY 4.0). The pinned files contain 2,848 Spanish training rows, 157 validation rows, and 131 test rows. Use `pilot.data.rows("fleet", "train", fleet_language="es")` for word-level deletion, punctuation, and casing labels. Use `pairs` with the same arguments for input and target strings. The loader defaults to English.

Training contains 1,448 fluent VoxPopuli examples (B) and 1,400 synthetic disruptions (C). Keep each source clip and its variants together. Spanish has no part A examples of natural disfluency. Fleet targets can retain recognition errors.

| Source | Use | Limits |
| --- | --- | --- |
| [ES-Port](https://github.com/Vicomtech/esport-corpus) (CC BY-SA 3.0 Spain) | Study annotated repetitions, false starts, and fillers in 1,170 support calls, about 535,000 tokens. | Spanish from Spain, specialized vocabulary. Inspect filtered turns before treating them as editing targets. |
| [Common Voice Spanish](https://commonvoice.mozilla.org/es/datasets) (CC0) | Use scripted prompts for casing and punctuation. Sample [spontaneous responses](https://github.com/common-voice/cv-dataset/blob/main/datasets/spontaneous-speech/README.md) to check natural pauses and fillers. | Inspect tag coverage and separate repeated prompts and speakers across splits. |
| [OpenSLR 72](https://www.openslr.org/72/) (CC BY-SA 4.0) | Run a recognizer on Colombian recordings and measure which names and words survive cleanup. | Volunteers read sentences. The references do not capture spontaneous corrections. |
| [CIEMPIESS TEST](https://huggingface.co/datasets/ciempiess/ciempiess_test) (CC BY-SA 4.0) | Reserve 3,558 clips of predominantly Mexican radio speech for independent evaluation. | Check transcription conventions before scoring punctuation. Keep this test set out of training. |

Use [HiTZ cap-punct-es](https://huggingface.co/HiTZ/cap-punct-es) as a comparison model for punctuation and casing. We found no verified open Spanish dataset pairing spontaneous raw dictation with the speaker's accepted edits. Collect a separate, consented Colombian evaluation set with those pairs. Score number, name, and negation preservation separately from formatting. The Spanish preview uses hand-written rules and no training data.

## Sources used in the pilot

| Source | Selected rows | Provenance and use |
|---|---|---|
| [Fleet Clean Tags](https://huggingface.co/datasets/Lucasgitguy-co/fleet-clean-tags) | English only. 7,056 train, 390 validation, 402 test | Lucasgitguy-co, CC BY 4.0. Fleet-2 outputs from DisfluencySpeech by Wang and Herremans and VoxPopuli. A covers real disfluency, B fluent speech, C synthetic corruptions of B. Keep B and C grouped. The supplied clean text can retain recognition errors. |
| [Dictation Cleanup v3](https://huggingface.co/datasets/hasanchadaram/dictation-cleanup) | 1,717 alignable training rows out of 2,571. Test all 340. | Synthetic, Apache 2.0. Drop insertions and replacements only for the pilot's training labels. |
| [Kanso Dictation Bench v1](https://huggingface.co/datasets/BuilderHelm/Kanso-Dictation-Bench-v1) | 1,200 formatting and 300 preservation cases. Evaluation only. | BuilderHelm AI, 2026. Original rows and transformation annotations under CC BY 4.0. Adaptations include Hugging Face Smol-rewrite and Everyday Conversations under Apache 2.0. Keep attribution and source fields. |
| [Koedesk STT Bench](https://huggingface.co/datasets/koedesk/stt-bench) | 2,800 English hypotheses for 200 FLEURS test utterances. Evaluation only. | Koedesk, CC BY 4.0. References from FLEURS by Conneau et al. Group by utterance. The publisher sells a dictation product. |

See [the Fleet card](https://huggingface.co/datasets/Lucasgitguy-co/fleet-clean-tags) for all source credits, including the unused Korean data from Zeroth-Korean by Atlas Guide Inc. and Gridspace Inc. and FLEURS. We filtered languages, converted word labels to features and trained a new model. Evaluation scripts cache original files locally. Exclude the cache from distribution. [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/) and [Apache 2.0 terms](https://www.apache.org/licenses/LICENSE-2.0) apply to their respective sources.

## Direct cleanup pairs

P0 means start here. P1 means add examples for a measured weakness. P2 means keep separate for research or optional modes. Each link points to the publisher's data, documentation or paper. The access notes describe published terms. Check upstream rights before use, including evaluation.

| Priority and source | What the source provides | Best use | Access and license flags |
|---|---|---|---|
| P0 [Barali dictation cleanup](https://github.com/AbhishekBarali/dictation-cleanup-dataset) | 3,337 hand-authored training pairs, including 1,535 unchanged outputs. The author excluded real ASR rows from the release. | Train conservative edits. Keep all 374 held-out rows separate. The 123-row benchmark overlaps that set. | Public JSONL, CC BY 4.0 |
| P0 [Dictation Cleanup](https://huggingface.co/datasets/hasanchadaram/dictation-cleanup/blob/main/README.md) | Synthetic notation-v3 has 2,571 train, 340 validation and 340 test pairs. It covers spoken symbols, layout and literal punctuation words. | Train on v3 alone. It includes v2 examples. Review number and list conventions before merging. | Public JSONL, Apache 2.0 |
| P1 [Aawaaz](https://huggingface.co/datasets/shantanugoel/aawaaz-transcript-cleanup-dataset/blob/main/README.md) | 22,785 agent-generated pairs across domains including email, lists, clinical notes and creative writing | Sample messages and lists. Reject targets that invent details or rewrite tone. Keep generated families together. | Public, MIT per card |
| P1 [Dictation Speech](https://huggingface.co/datasets/ductai199x/dictation-speech) | 103,486 synthetic speech clips with transcript and final_text fields, including repairs and commands | Extract text only. Group renditions of the same message before splitting. Clip count overstates unique text count. | Public card with row-level source and license fields. Some rows carry CC BY-SA 4.0. Audit each source. |

## Recognition errors, repairs and formatting

| Priority and source | Evidence and recommended use | Access and license flags |
|---|---|---|
| P1 [HyPoradise](https://papers.nips.cc/paper_files/paper/2023/hash/6492267465a7ac507be1f9fd1174e78d-Abstract-Datasets_and_Benchmarks.html) and [GenSEC release](https://huggingface.co/datasets/GenSEC-LLM/SLT-Task1-Post-ASR-Text-Correction) | The paper reports over 316,000 lists of ASR hypotheses paired with transcripts. Use only the top hypothesis as input. Test word recovery separately from cleanup. Never select the closest hypothesis using the answer. | Public GenSEC card lists Apache 2.0. Verify each underlying corpus and split. The paper count covers the full benchmark. |
| P1 [Disfl-QA](https://github.com/google-research-datasets/Disfl-QA) | About 12,000 human-written disfluent questions paired with original questions. Train self-correction and test whether the editor keeps the intended entity without answering. | Public JSON, CC BY 4.0. Track SQuAD provenance. |
| P1 [Nyra verbatim speech benchmark](https://github.com/nyrahealth/nyra_verbatim_speech_benchmark) | 4,957 English clips with verbatim annotations. Compare recognizer outputs for repeats, fragments and fillers. Have reviewers mark which words to remove before scoring cleanup. | Public benchmark, MIT repository. Verify recording and transcript rights separately. |
| P1 [LibriSpeech-PC](https://openslr.org/145/) | Manifests follow the original LibriSpeech splits. Pair plain transcripts with restored case and punctuation. Test proper names and sentence boundaries. Limit book dialogue. | Public download, CC BY 4.0 |
| P1 [Google Text Normalization Challenge](https://www.kaggle.com/google-nlu/text-normalization) | Google generated spoken forms from written text with Kestrel. Reverse English examples for inverse text normalization (ITN). Reassemble sentences and retain unchanged words. Drop ambiguous mappings. | Kaggle hosts the files. Check account requirements and source terms before training. |
| P1 [Numb3rs](https://huggingface.co/datasets/NNstuff/Numb3rs/blob/main/README.md) | 10,131 written and spoken examples with synthetic audio. Test money, units, times, fractions and phone numbers by class. Hold out number patterns. | Public, CC BY-SA 4.0. Keep separate pending share-alike review. |

## Real speech and noise

Run the deployment recognizer offline and cache its top transcript. Feed only text to the editor. A verbatim reference supports word error analysis. A reviewer must supply the desired edited output for end-to-end scoring.

| Priority and source | Best use | Access and license flags |
|---|---|---|
| P0 test [Lemon streaming dictation](https://github.com/heylemon-ai/streaming-dictation-asr) | One speaker read 106 scripted English messages, including 73 quiet, 17 fan-noise and 16 whispered clips. Test silence separately with 10 no-speech clips. Avoid claims about speaker diversity. | Public repository under Apache 2.0. Check the linked audio release and external suites separately. |
| P1 test [AMI meetings](https://groups.inf.ed.ac.uk/ami/corpus/) | 100 hours of meetings. Select single-speaker turns with interruptions, restarts and distant microphones. Hold out entire meetings and speakers. | [Download page](https://groups.inf.ed.ac.uk/ami/download/) lists CC BY 4.0 for manual annotations v1.6.2. Check signal terms separately. |
| P1 test [Earnings-21 and Earnings-22](https://github.com/revdotcom/speech-datasets) | 44 calls totaling about 39 hours with entity and punctuation tags in 2021. The 2022 collection adds 125 calls totaling about 119 hours across regions. Test names, financial quantities and accents. | Public files. [Earnings-21 text terms](https://github.com/revdotcom/speech-datasets/blob/main/earnings21/LICENSE.md) specify CC BY-SA 4.0. Check audio and Earnings-22 independently. |
| P1 diagnostic [LibriSpeech](https://www.openslr.org/12/) and [OpenSLR noise and room responses](https://www.openslr.org/28/) | About 1,000 hours of read speech. Decode the same utterance clean and with added noise to isolate ASR-induced regressions. Keep all variants together, including LibriSpeech-PC. | Public downloads. LibriSpeech uses CC BY 4.0 and SLR28 lists Apache 2.0. Track component sources. |

## Optional grammar and style

| Priority and source | Best use | Access and license flags |
|---|---|---|
| P2 [GYAFC](https://aclanthology.org/N18-1012/) | Roughly 110,000 informal and formal sentence pairs from Yahoo Answers. Test explicit formalization and preservation of facts. | [Author repository](https://github.com/raosudha89/GYAFC-corpus) gives no clear current download grant. Confirm Yahoo access and reuse rights first. |
| P2 [CoEdIT](https://huggingface.co/datasets/grammarly/coedit) | About 69,000 public instruction examples. Filter by editing task. Keep paraphrase and simplification out of default cleanup. | Public card lists Apache 2.0. Check source datasets and overlap with grammar tests. |
| P2 [JFLEG](https://github.com/keisks/jfleg) | 754 development and 747 test sentences with four fluency corrections each. Evaluate alternative acceptable edits in research. | Public, CC BY-NC-SA 4.0. Exclude from commercial use without permission. |
| P2 [Write & Improve + LOCNESS, FCE, Lang-8 and NUCLE](https://www.cl.cam.ac.uk/research/nl/bea2019st/) | W&I + LOCNESS spans 43,169 sentences across splits. Use learner edits for agreement and articles. Essay errors differ from dictation errors. | BEA lists noncommercial terms, direct downloads for the first two releases and request forms for Lang-8 and NUCLE. Verify current availability. |
| P2 [C4 200M](https://github.com/google-research-datasets/C4_200M-synthetic-dataset-for-grammatical-error-correction) | Synthetic grammar corruptions at web scale. Sample only a missing error class. Avoid overwhelming the small direct corpus. | Public. CC BY 4.0 covers corruption edits. Check rights to underlying text separately. |

## Fill the gaps and measure regressions

1. **Collect a real holdout first.** With consent, capture the exact ASR string, accepted text, edit mode and recognizer version. Include unchanged messages. Remove sensitive content and exclude later changes of intent. Split by speaker and session before generating variants.
2. **Generate contrast pairs.** Pair “new line” as a command with “the new line of products.” Contrast “Tuesday, sorry, Thursday” with “Tuesday or Thursday.” Include emphatic repetition, quoted commands, partial corrections, empty filler-only input and already formatted text.
3. **Protect fragile spans.** Vary email addresses, URLs, file paths, code identifiers, decimal points, leading zeros, dates and units. Mix long paragraphs with short messages. Learn substitutions from real ASR alignments. Keep ambiguous names unchanged when text gives no evidence for a correction.
4. **Audit before mixing.** Record source revision, license, split, speaker or template family and transformation. Deduplicate across sources against frozen tests. Add one auxiliary source at a time and retain it only if it improves real dictation.
5. **Compare against copying the input.** Report unchanged-input accuracy, unnecessary edits, exact preservation of names, values and negation, repair accuracy, punctuation F1 and case accuracy. Review valid formatting alternatives manually. Report real and synthetic scores separately.
