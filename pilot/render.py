import re

from .features import key
from .normalize import normalize


FILLERS = {"um", "uh", "uhh", "umm", "erm", "er", "ah", "hmm"}
DISCOURSE = {"well", "so", "basically"}
REPEATABLE = {"i", "we", "they", "you", "he", "she", "a", "the", "to", "it", "and", "in", "of"}
EXPAND = {"can't": "cannot", "won't": "will not", "we're": "we are", "i'm": "I am",
          "don't": "do not", "isn't": "is not", "gonna": "going to", "wanna": "want to"}


def deletions(words, scores, style):
    tokens = [key(w) for w in words]
    drop = []
    for i, (word, score) in enumerate(zip(tokens, scores)):
        repeated = word in REPEATABLE and tokens[i + 1:i + 2] == [word]
        candidate = repeated or (style >= 0.25 and word in DISCOURSE)
        hesitation = word in {"um", "uh", "umm", "uhh", "erm"} and not words[i].isupper()
        if i + 1 < len(tokens) and tokens[i + 1] in {"is", "means", "was"}:
            hesitation = False
        duplicate = repeated and word in {"i", "a", "the", "we", "to"}
        drop.append(hesitation or duplicate or (candidate and score >= 0.9 - 0.4 * style))
    for i in range(len(tokens) - 1):
        if tokens[i:i + 2] in (["you", "know"], ["i", "mean"]) and style >= 0.25:
            drop[i] = drop[i + 1] = min(scores[i:i + 2]) >= 0.8 - 0.4 * style
    return drop


def render(text, style, predictor, *, neural=True, numbers=True):
    if not 0 <= style <= 1:
        raise ValueError("style must be between 0 and 1")
    if not text.strip() or re.search(r"\s{2,}|[\r\n\t]", text):
        return text
    source = normalize(text) if numbers else text
    words = source.split()
    if neural:
        scores, confidence, marks = predictor(words)
        drop = deletions(words, scores, style)
    else:
        drop = [key(w) in FILLERS for w in words]
    result = []
    has_end = source.endswith((".", "?", "!", '"', "”"))
    for i, word in enumerate(words):
        if drop[i]:
            continue
        token = key(word)
        if style >= 0.8 and token in EXPAND and word.lower().startswith(token):
            expanded = EXPAND[token]
            if word[0].isupper():
                expanded = expanded[0].upper() + expanded[1:]
            word = expanded + word[len(token):]
        if (not result or result[-1].endswith(("!", "?", ".")) or word == "i"):
            if word.islower() and re.fullmatch(r"[a-z' ]+[,.?!]?", word):
                word = word[0].upper() + word[1:]
        if (neural and not has_end and style >= 0.25 and confidence[i] > 0.9
                and i < len(words) - 1 and word.isalpha() and marks[i]):
            word += " ,.?!"[marks[i]]
        result.append(word)
    if not result:
        return text
    if not has_end and style >= 0.25 and not result[-1].endswith((".", "!", "?", ",")):
        if "@" not in result[-1] and "://" not in result[-1]:
            question = re.match(r"^(?:who|where|what|when|why|how|could you|can you|would you|do you)\b",
                                " ".join(result), re.I)
            result[-1] += "?" if question or (neural and marks[-1] == 3) else "."
    return " ".join(result)
