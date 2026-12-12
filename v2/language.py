"""Local English edits for dictation. Style ranges from 0 to 1."""

import re


_LABEL = r"[a-z0-9]+(?:[-_][a-z0-9]+)*"
_DOT = r"(?:\s+dot\s+|\.)"
_HOST = rf"{_LABEL}(?:{_DOT}{_LABEL}){{0,4}}{_DOT}(?:com|net|org|edu|gov|mil|io|ai|co|dev|app|info|biz|me|us|uk|ca|de|fr|au|in|xyz|tech|cloud)"
_LOCAL = rf"{_LABEL}(?:(?:\s+(?:dot|dash|hyphen|underscore|plus)\s+|[.+]){_LABEL})*"
_ADDRESS = re.compile(
    rf"(?<![\w@./-])(?:(?P<local>{_LOCAL})(?:\s+at(?:\s+sign)?\s+|@)|"
    rf"(?P<scheme>https?|h t t p(?: s)?)\s+(?:colon\s+)?(?:double slash|slash slash)\s+)?"
    rf"(?P<host>{_HOST})\b(?P<path>(?:\s+(?:forward )?slash(?:\s+{_LABEL})?)*)",
    re.I | re.ASCII,
)
_SYMBOLS = {"dot": ".", "dash": "-", "hyphen": "-", "underscore": "_", "plus": "+"}


def _address(match: re.Match) -> str:
    local, scheme, host, path = match.groups()
    if not any(c.isspace() for c in match[0]):
        return match[0]
    prefix = ""
    if local:
        prefix = re.sub(r"\s+(\w+)\s+", lambda m: _SYMBOLS[m[1]], local.lower()) + "@"
    elif scheme:
        prefix = scheme.lower().replace(" ", "") + "://"
    host = re.sub(_DOT, ".", host.lower())
    path = re.sub(r"\s+(?:forward )?slash\b\s*", "/", path, flags=re.I)
    return prefix + host + path


_DAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)day"
_MONTH = r"january|february|march|april|may|june|july|august|september|october|november|december"
_NUMBER = r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|\d+(?:[.:]\d+)?)"
_MARKER = r"\s*[,—-]?\s+(?:no(?:\s*,?\s+(?:wait|make that|i mean))?|sorry|actually|i mean|make that|correction|scratch that)\s*[,—-]?\s+"
_CORRECTIONS = [
    re.compile(rf"\b(?:{kind})\b{_MARKER}(?=(?:{kind})\b)", re.I)
    for kind in (
        _DAY, _MONTH, "today|tomorrow|yesterday", "morning|afternoon|evening",
        rf"{_NUMBER}(?:\s+{_NUMBER}){{0,5}}(?:\s*[ap]\.?m\.?)?",
        "this week|next week|last week", "left|right", "yes|no",
    )
]
_REPEAT = re.compile(
    rf"\b(?P<start>\w+(?: \w+){{1,3}}) +\w+(?: +\w+){{0,3}}{_MARKER}(?P=start)\b",
    re.I,
)


def _correct(text: str) -> str:
    if not re.search(r"\b(no|sorry|actually|mean|that|correction)\b", text, re.I):
        return text
    text = re.sub(r"\b(?:oh )?wait[, ]+i (?:mean|meant)\b|no[, ]+sorry\b", "make that", text, flags=re.I)
    text = re.sub(r"\b(room|order|gate|ticket|flight|platform|version) [\w-]+ (?:scratch that|make that) \1\b",
                  r"\1", text, flags=re.I)
    text = re.sub(r"\b([A-Z][a-z]+) (?:make that|scratch that|no i meant) (?=[A-Z][a-z]+\b)", "", text)
    text = _REPEAT.sub(r"\g<start>", text)
    text = re.sub(
        rf"\b(on|at|by|from|until) (?:{_DAY}|{_NUMBER}){_MARKER}\1 (?=(?:{_DAY}|{_NUMBER})\b)",
        r"\1 ", text, flags=re.I,
    )
    for rule in _CORRECTIONS:
        text = rule.sub("", text)
    return text


_REPAIRS = (
    (r"their (?=(?:going to|working on|trying to|supposed to|waiting for)\b)", "they're "),
    (r"brake (?=(?:even|the news|a record|the rules|down the|into|away from)\b)", "break "),
    (r"plain (?=(?:lands|takes off|flew|ticket|crashed|arrives|departed)\b)", "plane "),
    (r"bored (?=(?:meeting|members?|of directors|of trustees|chair|resolution)\b)", "board "),
    (r"((?:we|you|i|they|will|would|might|may|do) )knead (?=(?:your|our|help|a|an|to|more|some|their)\b)", r"\1need "),
    (r"((?:unmute|mute|check|connect|enable|disable|test) (?:the|your|my) )mike\b", r"\1mic"),
    (r"your (?=(?:going to|supposed to|welcome\b|absolutely right\b|the only\b))", "you're "),
    (r"you['’]re (?=(?:email|phone|address|name|team|help|feedback|time|report|account)\b)", "your "),
    (r"there (?=(?:going to|supposed to|working on|trying to|waiting for)\b)", "they're "),
    (r"(?:there|they['’]re) (?=(?:website|office|address|names|parents|children|accounts)\b)", "their "),
    (r"their (?=(?:is|are|was|were) (?:a|an|some|no|any|two|three)\b)", "there "),
    (r"its (?=(?:going to|been|a good|a great|important to|time to)\b)", "it's "),
    (r"it['’]s (?=(?:own|original|current) (?:name|value|version|location|state)\b)", "its "),
    (r"(is|are|was|were|costs|takes) to (much|many)\b", r"\1 too \2"),
    (r"to (?=(?:late|expensive|early|busy|far away)\b)", "too "),
    (r"(\b(?:could|would|should|might|must)) of (?=\w+(?:ed|en)\b|been\b|done\b|gone\b)", r"\1 have "),
    (r"(we|you|they) was(?= going to\b)", r"\1 were"),
    (r"(he|she|it) (?:don't|don’t|do not)(?= \w)", r"\1 doesn't"),
    (r"(we|they|you) has(?= \w)", r"\1 have"),
    (r"^(he|she|it) have(?= (?:a|an|the|been|already)\b)", r"\1 has"),
    (r"alot\b", "a lot"),
)
_CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "don't": "do not", "doesn't": "does not",
    "didn't": "did not", "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
    "wouldn't": "would not", "couldn't": "could not", "shouldn't": "should not",
    "i'm": "I am", "it's": "it is", "that's": "that is", "let's": "let us",
    **{p + "'re": p + " are" for p in ("we", "you", "they")},
    **{p + "'ve": p + " have" for p in ("I", "we", "you", "they")},
    **{p + "'ll": p + " will" for p in ("I", "we", "you", "they", "he", "she", "it")},
}
_CONTRACTIONS = {key.lower(): value for key, value in _CONTRACTIONS.items()}
_EXPAND = re.compile(r"\b(?:" + "|".join(_CONTRACTIONS).replace("'", "['’]") + r")\b", re.I)


def _expand(match: re.Match) -> str:
    key = match[0].lower().replace("’", "'")
    if key in ("it's", "that's"):
        following = match.string[match.end():]
        if re.match(r" (?:been|got|gone|become|taken|made|just|already|\w+ed)\b", following, re.I):
            return match[0]
    value = _CONTRACTIONS[key]
    return value[0].upper() + value[1:] if match[0][0].isupper() else value


def prepare(text: str, style: float) -> str:
    """Resolve spoken forms before the caller converts numbers and adds punctuation."""
    if "dot" in text.lower() or "." in text:
        text = _ADDRESS.sub(_address, text)
    text = _correct(text)
    for pattern, replacement in _REPAIRS:
        text = re.sub(r"\b" + pattern, replacement, text, flags=re.I)
    if style >= 0.35:
        text = re.sub(r"\b(gonna|wanna|gotta)\b", lambda m: {
            "gonna": "going to", "wanna": "want to", "gotta": "have to",
        }[m[0].lower()], text, flags=re.I)
    if style >= 0.55:
        text = re.sub(
            r"^((?:hi|hey|hello|dear) [a-z][a-z'-]*) (?=(?:i|we|can|could|would|please|thank|thanks|just|here)\b)",
            r"\1, ", text, flags=re.I,
        )
    if style >= 0.65:
        text = re.sub(r"^(?:so|hey|just to be clear),? +(?=(?:the |we |i |can you |could you ))", "", text, flags=re.I)
        text = re.sub(r"^would you mind (sending|sharing|checking|reviewing|confirming|calling|forwarding) ",
                      lambda m: "could you " + m[1][:-3] + " ", text, flags=re.I)
        text = re.sub(r"(^|[.!?]\s+|^(?:hi|hello|hey|dear) [\w\x27-]+, )(?:can|could) you (?:please )?(?=(?:send|share|check|review|confirm|provide|update|let|help|call|email|schedule|move|forward|tell)\b)",
                      r"\1could you please ", text, flags=re.I)
    return text


_GREETING = re.compile(r"^(Hi|Hello|Hey|Dear)[, ]+([A-Z][\w'-]*|team|everyone|all)[,.!]\s+")
_SIGNOFF = re.compile(r"(?<=[.!?])\s+(Thanks|Thank you|Best regards|Kind regards|Regards|Sincerely|Best)[,.!]?(?:\s+([A-Z][\w'-]*(?: [A-Z][\w'-]*)?)\.?)?$")


def finish(text: str, style: float) -> str:
    """Apply register and layout changes after sentence formatting."""
    if style >= 0.65:
        text = re.sub(r"([.!?]\s+)Can you (?=(?:send|share|review|confirm|help|provide|forward|check)\b)",
                      r"\1Could you please ", text)
        text = re.sub(
            r"(^|[.!?]\s+)(Send|Share|Review|Confirm|Provide|Forward|Email|Call)(?= (?:me|us|the|this|that|your)\b)",
            lambda m: m[1] + "Please " + m[2].lower(), text,
        )
    if style >= 0.75:
        text = _EXPAND.sub(_expand, text)
        text = re.sub(r"(^|[.!?]\s+)Thanks(?= for\b)", r"\1Thank you", text)
    if style >= 0.55 and (greeting := _GREETING.match(text)):
        hello, name = greeting.groups()
        if style >= 0.75 and hello in ("Hi", "Hey"):
            hello = "Hello"
        body = text[greeting.end():]
        if closing := _SIGNOFF.search(body):
            signoff, sender = closing.groups()
            if signoff == "Thanks" and style >= 0.75:
                signoff = "Thank you"
            body = body[:closing.start()] + "\n\n" + signoff + (",\n" + sender if sender else ".")
        text = f"{hello} {name},\n\n{body[0].upper()}{body[1:]}"
    return text
