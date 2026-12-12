# Spanish preview

The 776,493-byte [language pack](es.zip) contains a word deletion model, a 6,221-entry vocabulary, formatting rules, and [credits](NOTICE.md). The runtime can remove a likely hesitation or repeated phrase when the model scores it at least 0.9. Rules still handle leading hesitations and sentence formatting.

## Fleet evaluation

We trained the convolutional detector on 2,848 Spanish Fleet training rows and a second version of each row with lowercase words and edge punctuation stripped. The 157 validation rows selected epoch 12 and a logit offset of -1.5. Validation deletion F1 reached 87.0%.

The 131 test rows come from 66 source clips. They include 66 fluent transcripts and 65 versions with synthetic disruptions. At a 0.5 threshold, the detector found 124 of 139 labeled deletions and proposed three incorrect deletions. Precision reached 97.6%, recall 89.2%, and F1 93.2%.

The complete editor uses stricter checks. We compared its words with the input words that Fleet labels for retention. We stripped edge punctuation and lowercased the input, then ignored case and punctuation when scoring. These results measure word cleanup only.

| Metric | Rules preview | With model |
| --- | ---: | ---: |
| Exact word sequences | 66/131 | 85/131 |
| Word errors across 3,612 target words | 138 | 79 |
| Fluent word sequences preserved | 66/66 | 66/66 |

Warm CPU editing took 0.26 ms at the median and 0.43 ms at the 95th percentile over one pass through 131 normalized Fleet rows. This excludes installation, model loading, and speech recognition.

## Latin American speech

We lowercased and removed punctuation from existing transcripts. We compared word sequences before and after editing. Neither corpus supplies accepted cleanup targets, so change counts cannot measure accuracy.

- [OpenSLR 72](https://www.openslr.org/72/) includes Colombian read speech. Eloq changed six of 4,903 rows. All six contained repeated words or phrases across three prompts recorded twice.
- [CIEMPIESS TEST](https://huggingface.co/datasets/ciempiess/ciempiess_test) includes mostly Mexican radio conversations. The rules changed six of 3,558 rows. The new editor changed 760. We inspected repeated year fragments and tightened number safeguards, so treat this as development data. Intentional repetitions can still disappear.

## Reproduce

Use the [research environment](../pilot/README.md) with PyTorch, ONNX, ONNX Runtime, NumPy, and RapidFuzz. From the project root, run the following commands to evaluate the pinned download. The evaluator fetches public transcript files into the ignored pilot cache and writes [aggregate results](es.results.json).

```sh
python -m v2 --install-language es
python -m scripts.evaluate_spanish
```

To retrain, run `python -m scripts.train_spanish`. This overwrites `packs/es.zip`. The installer uses the pinned commit and SHA-256 in `v2/packs.py`. Update both when distributing new weights.
