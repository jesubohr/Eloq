"""Local US English dictation editor. All session state stays in process."""
import re

from .boundaries import classify
from .language import prepare, finish
from .lexicon import correct, ending
from .prose import predict
from .preservation import preserve, targeted
from .values import normalize
from .vocabulary import Vocabulary, apply_vocabulary

PROTECT = re.compile(r'https?://\S+|[\w.+%-]+@[\w.-]+\.\w+|(?:[\w-]+\.)+(?:com|org|net|io|dev|ai)(?:/\S*)?|'
                     r'\x60[^\x60]+\x60|"[^"]+"|“[^”]+”|(?:[A-Za-z]:\\|--)\S+|\b\w+_\w+\b', re.I)
FILL = re.compile(r"(?<![\w'-])(?:um+|uh+|erm+|uhm+)\b(?!\s+(?:is|means|as|and uh)\b)[, ]*", re.I)
SIMPLE = set("i we it he she they you my our a an the to and for of in on but so can would could".split())
QUESTION = re.compile(r"^(?:(?:hi|hey|hello|okay|so|please|well)[, ]+)*(?:"
                      r"(?:what|how|why|where|when|who|which|whose)\b|"
                      r"(?:do|does|did|can|could|would|will|may|should|are|is|have|has|was|were|am) "
                      r"(?:you|we|i|they|he|she|it|there|anyone|anybody|the|this|that|these|those)\b)", re.I)
TITLE = re.compile(r"^(?:mon|tues|wednes|thurs|fri|satur|sun)day$|^(?:january|february|april|june|july|august|september|october|november|december)$", re.I)
INITIALS = set("api cpu gpu html http https sql json usb pdf url pin sdk ssh css csv ui ux llm ai github nyc uk usa nasa fbi faq ceo cfo".split())
IMPERATIVE = re.compile(r"^(?:please |show me |tell me |let me |send |call |see you |explain |check |confirm |give me |remind me |make |delete |move |open |use )", re.I)


def clean_speech(text, style):
    if not re.search(r"\b(?:um+|uh+|uhm+|erm+|you know|i mean|basically|well)\b|\b(\w+) +\1\b|\b(\w+ \w+) +\2\b", text, re.I):
        return text
    original = text
    if style >= .25 and re.search(r"\b(\w+) +\1\b", text, re.I):
        from .disfluency import probabilities
        words = text.split()
        scores = probabilities(words)
        for i in range(len(words)-1):
            if (words[i] == words[i+1] and words[i].islower() and words[i].isalpha()
                    and words[i] in {"part","on","in","of","at","with","as","from","for","by","into","this","these","my","your","their"}
                    and scores[i] > .8):
                words[i] = ""
        text = " ".join(w for w in words if w)
    if style >= .25:
        text = re.sub(r"^(?:(?:um+|uh+|erm+|so|i mean|you know)[, ]+){2,}", "", text, flags=re.I)
    if not re.match(r"^(?:um+|uh+|erm+) was\b", text, re.I):
        def hesitate(m):
            if re.search(r"\b(?:word|say|saying|said|use|called|spell|type|write|wrote|letter|sound|like) $",
                         m.string[max(0, m.start()-12):m.start()], re.I):
                return m[0]
            return ""
        text = FILL.sub(hesitate, text).strip(" ,")
    if not text:
        return original
    words = text.split()
    keys = [w.lower().strip(".,!?") for w in words]
    i = 0
    while i < len(keys):
        for width in range(min(8, (len(keys) - i) // 2), 0, -1):
            if keys[i:i + width] != keys[i + width:i + 2 * width]:
                continue
            if width == 1 and keys[i] not in SIMPLE:
                continue
            if width > 1 and not FILL.search(original) and not any(k in SIMPLE for k in keys[i:i + width]):
                continue
            if any(not w.replace("'", "").isalpha() or w.lower() in {"no","not","one","two","zero","oh","double","very","never"} for w in words[i:i + width]):
                continue
            del keys[i:i + width]
            del words[i:i + width]
            break
        else:
            i += 1
    text = " ".join(words)
    if style >= .25 and re.search(r"\b(you know|i mean|basically|well|like)\b", text, re.I):
        text = discourse(text, style)
    return text or original


def discourse(text, style):
    from .disfluency import probabilities
    words = text.split()
    probs = probabilities(words)
    keys = [w.strip(".,!?").lower() for w in words]
    for i, word in enumerate(keys):
        if keys[i:i+2] in (["you", "know"], ["i", "mean"]):
            if i and keys[i-1] in {"wait","no","sorry","actually","oh","what","really"}:
                continue
            if (i and keys[i:i+2] == ["you", "know"] and keys[i-1] in {"and","or","but","that","a","the","to","of"}
                    and i+2 < len(keys) and keys[i+2] in {"i","we","they","a","an","the","really","very","quite","pretty"}):
                words[i:i+2] = ["", ""]
                continue
            if keys[i:i+2] == ["you","know"] and i and words[i-1].endswith(",") and words[i+1].endswith(",") and min(probs[i:i+2]) > .5:
                words[i:i+2] = ["", ""]
                continue
            if min(probs[i:i+2]) >= .91 - .25 * style and i+2 < len(keys):
                if i and keys[i-1] in {"do","did","don't","if","that","what","how","wish","let","as"}:
                    continue
                if keys[i+2] not in {"what","why","where","when","how","that","it","this","me","him","her"}:
                    words[i:i+2] = ["", ""]
        elif word in {"well","basically"} and probs[i] >= .86 and (i == 0 or word == "basically"):
            words[i] = ""
        elif word == "like" and probs[i] > .91 and i > 0 and i+1 < len(keys):
            if keys[i-1] not in {"i","you","they","we","would","don't","do","looks","feel","sounds","like"} and keys[i+1] != "like":
                words[i] = ""
    return " ".join(w for w in words if w)


def punctuate(text, style):
    words = text.split()
    if not words:
        return text
    if len(words) > 180:
        return " ".join(punctuate(" ".join(words[i:i+160]), style) for i in range(0, len(words), 160))
    cases, quality, marks, scores = classify(words)
    probs, capitals = predict(words)
    suggestions = probs.argmax(1).tolist()
    probs, capitals = probs.tolist(), capitals.tolist()
    question = bool(QUESTION.match(text))
    out = []
    start = 0
    for i, word in enumerate(words):
        key = word.lower().rstrip(".,?!")
        if word.islower() and re.fullmatch(r"[a-z'’-]+[,.?!]?", word):
            if key in INITIALS:
                word = ("GitHub" if key == "github" else key.upper()) + word[len(key):]
            elif i == start or key == "i" or key.startswith(("i'", "i’")) or TITLE.match(key) or (
                cases[i] == 2 and quality[i] >= .78 and (capitals[i] > .12 or quality[i] > .99)
                and key not in {"invoice","page","report","project","meeting","budget","team","version","room"}):
                word = word[0].upper() + word[1:]
            elif cases[i] == 1 and quality[i] >= .97 and 2 <= len(key) <= 4:
                word = word.upper()
        last = i == len(words) - 1
        if not word.endswith((".", "?", "!", ",", ";", ":")):
            if last:
                clause = " ".join(words[start:])
                choice = ending(clause)
                if IMPERATIVE.match(clause):
                    if style >= .25:
                        word += "."
                elif QUESTION.match(clause) or probs[i][4] > .53 or (marks[i] == 3 and scores[i] >= .45):
                    word += "?"
                elif .25 <= style < .8 and not re.search(r"\d|\ue000", clause) and (
                        choice == "!" or (probs[i][5] > .27 and len(words)-start >= 6 and
                        not re.match(r"^(?:please |send |from |by |on |at |in |the |to |move |use |we need |turn |you know |i'm going to |i am going to |do not |don't |we should |we cannot |we can't |you must )", clause, re.I)) or re.match(
                        r"^(?:congratulations|wow|amazing|that's (?:great|amazing|awesome)|excited to|i'm (?:so )?(?:excited|thrilled)|thank you|thanks|great to|fantastic|happy to|can't wait|i can't wait)\b", clause, re.I)):
                    word += "!"
                elif style >= .25:
                    word += "."
            elif marks[i] in (2, 3) and scores[i] > (.82 if question else .58) and i-start >= 1 and i < len(words)-2:
                word += "?" if marks[i] == 3 else "."
            elif suggestions[i] == 3 and probs[i][3] > .75:
                word += ":"
            elif key == "break" and words[i+1].lower() == "even":
                pass
            elif (marks[i] == 1 and scores[i] + probs[i][1] >= (.85 if style >= .25 else 1.32)) or (
                    style >= .25 and probs[i][1] > .82 and len(words) > 5):
                word += ","
        if word.endswith(("?", "!", ".")) and key not in {"mr","ms","dr","mrs","prof","e.g","i.e","p.m","a.m"}:
            start = i + 1
        out.append(word)
    return " ".join(out)


def line_edit(text, style):
    if not text.strip() or "\ue000" in text:
        return text
    saved = []

    def stash(m):
        saved.append(m[0])
        return "\ue000" + str(len(saved)-1) + "\ue001"

    source = PROTECT.sub(stash, text)
    if re.fullmatch(r"\ue000\d+\ue001[.!?]?", source):
        return text
    formatted = text[0].isupper() and text.endswith((".", "?", "!", "”", '"'))
    verbal = re.search(r"\b(?:dollars?|cents?|percent|euros?|dot|slash|scratch that|i meant|sorry|hyphen|hundred|thousand|[ap] m|pm|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve) am|new paragraph|bullet point)\b", source, re.I)
    cleaned = clean_speech(source, style)
    prepared = prepare(commands(targeted(correct(cleaned))), style)
    normalized = normalize(PROTECT.sub(stash, prepared))
    if formatted and style <= .5 and not verbal and normalized.endswith((".", "?", "!")):
        edited = normalized[:1].upper() + normalized[1:]
    else:
        edited = layout(normalized, style)
    for i, literal in enumerate(saved):
        tag = "\ue000" + str(i) + "\ue001"
        if edited.count(tag) != 1:
            return text
        if literal.endswith((".", "!", "?")):
            edited = edited.replace(tag + ".", tag)
        edited = edited.replace(tag, literal)
    return edited


MARKS = {"period": ".", "full stop": ".", "question mark": "?", "exclamation point": "!",
         "exclamation mark": "!", "comma": ",", "semicolon": ";", "colon": ":"}
DICTATED = re.compile(r" +(" + "|".join(MARKS) + r")(?= +|$)", re.I)


def commands(text):
    def replace(m):
        prefix = text[:m.start()].lower()
        suffix = text[m.end():].lstrip().lower()
        if re.search(r"\b(?:the|a|an|that|use|put|word|called|after|before|time|trial|grace|billing|pay|class|school|first|second|last|this|every|each|short|long|during|another|my|your|her|his|their|final|literal|say|type|no|add|end of)$", prefix):
            return m[0]
        mark = m[1].lower()
        if mark in {"comma","colon","semicolon"} and not suffix:
            return m[0]
        if mark == "colon" and (suffix.startswith("slash") or suffix.startswith("double slash")):
            return m[0]
        if mark == "period" and suffix and not re.match(r"(?:please|we|i|the|can|could|would|he|she|they|new|that|this|it|thank|thanks|let|send|do|you|next|now|also)\b", suffix):
            return m[0]
        return MARKS[mark]
    return DICTATED.sub(replace, text)


GREETING = re.compile(r"^(hi|hey|hello|dear)[, ]+([\w'-]+)[,.!] +(.+)$", re.I)
CLOSING = re.compile(r"[,!.? ]+(thanks|thank you|best regards|kind regards|sincerely|regards),? +([a-z'-]+)[.!]?$", re.I)
SECTION = re.compile(r"\s+(new paragraph|new line)\s+(?=(?:please|we|i|the|can|could|here|next|thank|dear|hi|hello|best|regards|let|do|this|that|you)\b)", re.I)


def layout(text, style):
    if SECTION.search(text):
        parts = SECTION.split(text)
        return "".join(("\n" if part.lower() == "new line" else "\n\n") if i % 2
                       else finish(punctuate(part, style), style) for i, part in enumerate(parts))
    if style >= .65 and (intro := GREETING.fullmatch(text)):
        greeting, name, body = intro.groups()
        if name.lower() not in {"can", "could", "there", "please", "how", "would"}:
            signoff = ""
            if (end := CLOSING.search(body)) and end.start() > 5 and end[2].lower() not in {"again","all","everyone","for","very","you"}:
                title = "Thank you" if end[1].lower() == "thanks" else end[1].capitalize()
                signoff = "\n\n" + title + ",\n" + end[2][0].upper() + end[2][1:]
                body = body[:end.start()]
            greeting = "Dear" if greeting.lower() == "dear" else "Hello"
            if name.lower() not in {"all", "everyone", "team"}:
                name = name[0].upper() + name[1:]
            return f"{greeting} {name},\n\n" + finish(punctuate(body, style), style) + signoff
    if style >= .5 and re.search(r"\b(?:questions|items|steps|points|reasons|tasks|things|options|list)\b", text, re.I):
        parts = re.split(r"\s+(?:first|second|third|fourth|fifth|next bullet|bullet point)[,.:]?\s+", text, flags=re.I)
        if len(parts) >= 3 and all(parts) and re.search(r"\b(?:first\b.+\bsecond|bullet point\b.+\b(?:next bullet|bullet point))\b", text, re.I):
            header = punctuate(parts[0], style).rstrip(".?!,:") + ":"
            return header + "\n" + "\n".join(f"{i}. {finish(punctuate(item, style), style)}"
                                             for i, item in enumerate(parts[1:], 1))
    return finish(punctuate(text, style), style)


def polish(text: str, style: float = .5, vocabulary: Vocabulary | None = None) -> str:
    if not 0 <= style <= 1:
        raise ValueError("style must be between 0 and 1")
    if vocabulary is not None:
        return apply_vocabulary(text, vocabulary, PROTECT, lambda value: _polish(value, style))
    return _polish(text, style)


def _polish(text, style):
    if not text.strip():
        return text
    kept = preserve(text, style)
    if kept is not None:
        return kept
    def edit(m):
        value = m[0]
        core = value.strip()
        if not core:
            return value
        before = len(value) - len(value.lstrip())
        return value[:before] + line_edit(core, style) + value[before+len(core):]
    return re.sub(r"[^\r\n\t]+", edit, text)
