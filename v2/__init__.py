"""Eloq provides local dictation cleanup."""
from .editor import polish
from .packs import install_language, LanguageError

__all__ = ["polish", "install_language", "LanguageError"]
