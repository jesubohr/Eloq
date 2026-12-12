"""Route each transcript to its language's editor."""
from .packs import language_code
from .vocabulary import PROTECT, Vocabulary, apply_vocabulary


def polish(text: str, style: float = .5, vocabulary: Vocabulary | None = None,
           *, language: str = "en") -> str:
    if not 0 <= style <= 1:
        raise ValueError("style must be between 0 and 1")
    code = language_code(language)
    if code == "en":
        from .english import edit
    elif code == "es":
        from .spanish import edit
    if vocabulary is not None:
        return apply_vocabulary(text, vocabulary, PROTECT, lambda value: edit(value, style))
    return edit(text, style)
