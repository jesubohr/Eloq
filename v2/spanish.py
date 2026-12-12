"""Conservative formatting for single Spanish utterances."""
from .packs import load_pack
from .vocabulary import PROTECT


def starts_with(text, phrases):
    return any(text == phrase or text.startswith(phrase + " ") for phrase in phrases)


def edit(text, style):
    rules = load_pack("es")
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
