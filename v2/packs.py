"""Install pinned language data explicitly. Editing never downloads files."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import urlopen


PACKS = {
    "es": (
        "https://raw.githubusercontent.com/jesubohr/Eloq/26c5b619bc833cc68ad6c86327d27ee1b34dfa76/packs/es.json",
        "101aee6918299399c4b7f28c1d74655ee3f3af3833a4e58a496f0673dcab4c19",
    ),
}


class LanguageError(ValueError):
    pass


def language_code(language):
    if isinstance(language, str):
        code = language.lower().replace("_", "-")
        if code in ("en", "en-us"):
            return "en"
        if code in PACKS:
            return code
        if re.fullmatch("es-([a-z]{2}|419)", code):
            return "es"
    raise LanguageError("Unsupported language. Use en (US English) or es (Spanish).")


def _path(code):
    folder = Path(os.environ.get("ELOQ_PACK_DIR", Path.home() / ".eloq" / "packs"))
    return folder / f"{code}-{PACKS[code][1][:12]}.json"


def _verify(data, code):
    if hashlib.sha256(data).hexdigest() != PACKS[code][1]:
        raise LanguageError(f"Invalid {code} pack. Run eloq --install-language {code} to reinstall.")


def install_language(language: str) -> Path:
    code = language_code(language)
    if code == "en":
        raise LanguageError("Eloq already includes US English.")
    path = _path(code)
    with urlopen(PACKS[code][0], timeout=30) as response:
        data = response.read(1024 * 1024)
    _verify(data, code)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        temp.write_bytes(data)
        temp.replace(path)
    return path


def load_pack(code):
    return _read_pack(_path(code), code)


@lru_cache
def _read_pack(path, code):
    try:
        data = path.read_bytes()
    except OSError as error:
        raise LanguageError(f"Cannot read {code} pack. Run eloq --install-language {code}.") from error
    _verify(data, code)
    return json.loads(data)
