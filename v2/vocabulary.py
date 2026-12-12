"""Match user spellings before speech cleanup and restore them after formatting."""
import re

PROTECT = re.compile(r'https?://\S+|[\w.+%-]+@[\w.-]+\.\w+|(?:[\w-]+\.)+(?:com|org|net|io|dev|ai)(?:/\S*)?|'
                     r'\x60[^\x60]+\x60|"[^"]+"|“[^”]+”|(?:[A-Za-z]:\\|--)\S+|\b\w+_\w+\b', re.I)

Vocabulary = list[str] | dict[str, str]
LETTERS = str.maketrans("0123456789", "abcdefghij")


def term(value):
    if not isinstance(value, str) or not value.strip() or any(c in value for c in "\r\n\t"):
        raise ValueError("Vocabulary entries must be nonempty, single-line strings.")
    return value.strip()


def key(value):
    return re.sub(" +", " ", value).lower()


def aliases(vocabulary):
    if isinstance(vocabulary, dict):
        return {key(term(source)): term(target) for source, target in vocabulary.items()}
    if not isinstance(vocabulary, list):
        raise ValueError("Expected a vocabulary list or dictionary.")
    names = {}
    for item in vocabulary:
        name = term(item)
        spaced = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)
        names[key(name)] = name
        names.setdefault(key(spaced), name)
    return names


def apply_vocabulary(text, vocabulary, protect, edit):
    names = aliases(vocabulary)
    if not names:
        return edit(text)
    phrases = [re.escape(name).replace(r"\ ", " +") for name in sorted(names, key=len, reverse=True)]
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(phrases) + r")(?!\w)", re.I)
    prefix = "eloqterm"
    lower = text.lower()
    while prefix in lower:
        prefix += "x"
    saved = {}

    def stash(match):
        target = names.get(key(match[0]))
        if target is None:
            return match[0]
        # Greeting and sign-off rules expect alphabetic names.
        suffix = str(len(saved)).translate(LETTERS)
        tag = prefix + suffix + "x"
        saved[tag] = target
        return tag.capitalize() if match[0][0].isupper() else tag

    parts = []
    start = 0
    for literal in protect.finditer(text):
        parts.extend((pattern.sub(stash, text[start:literal.start()]), literal[0]))
        start = literal.end()
    parts.append(pattern.sub(stash, text[start:]))
    result = edit("".join(parts))
    return re.sub(prefix + "[a-j]+x", lambda m: saved.get(m[0].lower(), m[0]), result, flags=re.I)
