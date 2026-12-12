# Download and integrate Eloq

Download assets from the [latest release](https://github.com/jesubohr/Eloq/releases/latest). No GitHub account or API key is required for public downloads.

| Asset | Contents |
| --- | --- |
| `eloq-<version>-py3-none-any.whl` | Installable Python package with code, all three models, vocabularies, licenses, and notices |
| `eloq-runtime.zip` | The same runtime code and weights in an `eloq/` directory, plus `INTEGRATION.md` |
| `eloq-weights.zip` | All three ONNX models, vocabularies, context data, licenses, and notices, plus `INTEGRATION.md` |
| `eloq-<version>.tar.gz` | Python source distribution that can rebuild the wheel |
| `release.json` | Version, asset names, sizes, and SHA-256 hashes for agents and download tools |
| `SHA256SUMS` | SHA-256 hashes for the release assets and manifest |

## Instructions for AI agents

1. Read `https://api.github.com/repos/jesubohr/Eloq/releases/latest` and select assets by `name`. Download from each asset's `browser_download_url`. Save the release `tag_name` so the app can pin its dependency.
2. Install the wheel with Python 3.11 or newer: `python -m pip install <downloaded-wheel-path>`. The wheel includes all weights. Dependency installation needs network access; inference runs offline on CPU.
3. Call `from eloq import polish`, then `polish(text, 0.5)`. Style ranges from 0 to 1. English is the default. For builds with language pack support, run `eloq --install-language es` once and pass `language="es"` for the Spanish rules preview. Version 0.2.0 supports English only.
4. For apps in other languages, keep `python -m eloq --jsonl` running. Write one JSON request per line and read one JSON response per line. See the bundled integration guide for vocabulary and error handling.
5. Verify downloaded assets against `SHA256SUMS` or `release.json`. Keep the license and notice files when you redistribute the runtime.

Stable latest-asset URLs:

```text
https://github.com/jesubohr/Eloq/releases/latest/download/eloq-runtime.zip
https://github.com/jesubohr/Eloq/releases/latest/download/eloq-weights.zip
https://github.com/jesubohr/Eloq/releases/latest/download/release.json
https://github.com/jesubohr/Eloq/releases/latest/download/SHA256SUMS
```

For reproducible builds, replace `latest/download` with `download/v0.2.0` (or the selected tag). The weights-only archive requires the matching Eloq code, tokenization, features, and rendering rules. The ONNX files alone do not implement the full editor.

To use the runtime ZIP, extract it and put its parent directory on your Python import path. Install the dependencies declared in `pyproject.toml`: `numpy>=1.26,<3` and `onnxruntime>=1.23.2,<2`.

## Publish a new version

Update `project.version` in `pyproject.toml`, commit the change, and push a matching tag:

```sh
git tag v0.2.0
git push origin v0.2.0
```

The release workflow builds the distributions, checks the tag against the package version, packages the runtime and weights, tests the installed wheel, and publishes the assets. Use a new version for each release. To retry a failed run before publication, run the workflow manually against the existing tag.

To build the same assets locally:

```sh
python -m pip install build
python -m build
python scripts/release.py v0.2.0
```
