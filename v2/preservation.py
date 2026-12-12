"""Minimal edits for text where the recognizer already supplied sentence structure."""
import re

from .values import normalize

LAYOUT = re.compile(r"(?:^|\n)\s*(?:[-*#>]|[0-9]+[.)])\s|[\n\t]|\x60|(?:^| )--[a-z]+")
BREAK = re.compile(r"(?<=[,.!?]) +new (line|paragraph)[.:,] +(?=[A-Z])", re.I)
CORRECTION = re.compile(
    r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|today|tomorrow)"
    r"[,!.] +(?:actually,? +)?(?:make that|no,?|sorry,?|I mean|rather|scratch that,?) +"
    r"(?=Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|today|tomorrow)", re.I)
LITERAL = re.compile(r"\b(?:literally|phrase|verbatim|spelled|say the words|exact words|dictation command|out loud)\b", re.I)
TECHNICAL = (
    (r"\b(?:ay pee eye|a p i)\b", "API"),
    (r"\b(?:gee gee you eff|g g u f)\b", "GGUF"),
    (r"\bpie torch\b", "PyTorch"),
    (r"\bsee eye (?=(?:pipeline|build|job|runner|check|workflow|server)\b)", "CI "),
    (r"\bsequel (?=(?:query|database|server|statement|table)\b)", "SQL "),
    (r"\b(?:jay son|j s o n) (?=(?:file|document|object|schema|field|payload)\b)", "JSON "),
    (r"\b([a-zA-Z]\w*) underscore ([a-zA-Z]\w*)\b", r"\1_\2"),
    (r"\bthe affect of\b", "the effect of"),
    (r"\b(will|may|might|can|could|would|should) effect (the|your|our)\b", r"\1 affect \2"),
    (r"\b(please|can you|could you) advice\b", r"\1 advise"),
    (r"\b(everyone|everything|anything|all) accept (the|for|that|this|me|you)\b", r"\1 except \2"),
    (r"\b(insure) that\b", "ensure that"),
    (r"\b(we|they|you) was\b", r"\1 were"),
    (r"\b(he|she|it) don't\b", r"\1 doesn't"),
)
RULES = [(re.compile(pat, re.I), sub) for pat, sub in TECHNICAL]


def targeted(text):
    for regex, sub in RULES:
        text = regex.sub(sub, text)
    return text


def preserve(text, style):
    if LAYOUT.search(text) or re.search(r"[^\x00-\x7f]", text) and not re.search(r"[A-Za-z]{2}", text):
        return text
    if re.search(r"[\u0370-\u1fff\u3040-\u9fff]", text):
        return text
    if style > .5 or not text or not text[0].isupper():
        return None
    if len(text.split()) > 60 and re.search(r"[.!?] [A-Z]", text):
        if LITERAL.search(text) or re.search(r'["“@]|\bhttps?://', text):
            return text
        # Keep existing boundaries in punctuated dictation. Restrict edits to explicit cues.
        text = re.sub(r"(?<!\w)(?:um+|uh+|erm+),? (?=[a-z])", "", text)
        text = re.sub(r"\b(the|a|we|and|to|of) \1\b", r"\1", text)
        return BREAK.sub(lambda m: "\n" if m[1].lower() == "line" else "\n\n", text)
    if loop := re.fullmatch(r"(.{2,80}?[.?!])(?: \1){2,}", text):
        return loop[1]
    if not text.endswith((".", "!", "?", "”", '"')):
        if re.search(r"\b(?:the|a|an|to|of|for|because|and|but|or|that|with|in|if|my|your|our)$", text):
            return text
        return None
    if LITERAL.search(text) or '"' in text or '“' in text:
        return text
    revised = BREAK.sub(lambda m: "\n" if m[1].lower() == "line" else "\n\n", text)
    revised = CORRECTION.sub("", revised)
    if revised != text:
        return revised
    if re.search(r"\b(?:um+|uh+|erm+|scratch that|make that|i meant|no sorry|dot|slash|at sign|bullet point)\b|\b(\w+) +\1\b|\b(?:you know|well|basically|i mean),", text, re.I):
        return None
    if "@" in text or "://" in text:
        return text
    return normalize(targeted(text))
