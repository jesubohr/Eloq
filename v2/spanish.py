"""Conservative formatting for single Spanish utterances."""
from .disfluency import probabilities
from .packs import load_pack
from .vocabulary import PROTECT


def starts_with(text, phrases):
    return any(text == phrase or text.startswith(phrase + " ") for phrase in phrases)


REPEATABLE = {"el", "la", "los", "las", "de", "en", "que", "para", "con", "yo", "me", "y"}
PRESERVE = {"no", "sí", "si", "ni", "nunca", "jamás", "sin", "muy", "más", "menos", "cero",
            "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
            "diez", "once", "doce", "trece", "catorce", "quince", "veinte", "treinta", "cuarenta",
            "cincuenta", "sesenta", "setenta", "ochenta", "noventa", "cien", "ciento", "mil",
            "millón", "millones"}


def deletions(words, scores, rules):
    # Require both strong neural evidence and a recognizable repair.
    drop = set()
    for i, word in enumerate(words):
        if scores[i] < .9:
            continue
        if word in rules["hesitations"] and i + 1 < len(words):
            drop.add(i)
            continue
        for width in range(1, 5):
            phrase = words[i:i + width]
            if (width == 1 and word not in REPEATABLE) or phrase != words[i + width:i + 2 * width]:
                continue
            if any(not w.isalpha() or not w.islower() or w in PRESERVE
                   or w.startswith(("dieci", "veinti")) or w.endswith(("cientos", "cientas")) for w in phrase):
                continue
            if min(scores[i:i + width]) >= .9:
                drop.update(range(i, i + width))
                break
    return drop


def edit(text, style, *, neural=True):
    rules, session, vocab = load_pack("es")
    core = text.strip()
    if (not core or any(c in text for c in "\r\n\t") or PROTECT.search(core)
            or any(c in core for c in ".?!¿¡:;…") or not core[0].isalpha()
            or not core[-1].isalnum()):
        return text
    start = len(text) - len(text.lstrip())
    end = start + len(core)
    if style >= .25:
        first, _, rest = core.partition(" ")
        if first.lower().rstrip(",") in rules["hesitations"] and rest.strip():
            core = rest.lstrip()
        if neural:
            words = core.split()
            scores = probabilities(words, (session, vocab))
            drop = deletions(words, scores, rules)
            if drop:
                core = " ".join(w for i, w in enumerate(words) if i not in drop)
    lower = core.lower()
    greeting = ""
    for phrase in rules["greetings"]:
        if lower.startswith((phrase + " ", phrase + ", ")):
            body = core[len(phrase):].lstrip(", ")
            if starts_with(body.lower(), rules["questions"]):
                greeting = core[:len(phrase)].capitalize() + ", "
                core = body
            break
    question = starts_with(core.lower(), rules["questions"])
    if not greeting:
        core = core[0].upper() + core[1:]
    result = greeting + "¿" + core + "?" if question else core + "."
    return text[:start] + result + text[end:]
