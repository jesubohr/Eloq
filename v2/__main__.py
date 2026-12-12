"""Command-line entry point for one edit or a resident JSON Lines process."""
import argparse
import json
import sys
from pathlib import Path

from .editor import polish
from .packs import install_language, LanguageError
from .vocabulary import aliases


def main():
    parser = argparse.ArgumentParser(description="Eloq polishes speech transcripts locally.")
    parser.add_argument("--language", default="en", help="Transcript language (en or es).")
    parser.add_argument("--install-language", metavar="CODE", help="Download a language pack and exit.")
    parser.add_argument("text", nargs="?", help="Read standard input if omitted.")
    parser.add_argument("--style", type=float, default=.5)
    parser.add_argument("--vocabulary", type=Path, help="Read preferred terms or corrections from a JSON file.")
    parser.add_argument("--jsonl", action="store_true", help="Keep the models resident between requests.")
    args = parser.parse_args()
    if args.install_language is not None:
        if args.text is not None or args.jsonl:
            parser.error("--install-language cannot edit text")
        try:
            print(install_language(args.install_language))
        except (OSError, LanguageError) as error:
            parser.error(str(error))
        return
    if not 0 <= args.style <= 1:
        parser.error("--style must be between 0 and 1")
    vocabulary = None
    if args.vocabulary:
        try:
            vocabulary = aliases(json.loads(args.vocabulary.read_text(encoding="utf-8-sig")))
        except (OSError, ValueError) as error:
            parser.error(f"--vocabulary: {error}")
    if args.jsonl:
        if args.text is not None:
            parser.error("--jsonl reads requests from standard input")
        for raw in sys.stdin.buffer:
            try:
                row = json.loads(raw)
                text = row["text"]
                style = row.get("style", args.style)
                if not isinstance(text, str) or type(style) not in (int, float):
                    raise ValueError()
                response = {"text": polish(text, style, row.get("vocabulary", vocabulary),
                                           language=row.get("language", args.language))}
            except LanguageError as error:
                response = {"error": str(error)}
            except (KeyError, TypeError, ValueError):
                response = {"error": "Expected text, style from 0 to 1, and an optional vocabulary list or dictionary of strings."}
            print(json.dumps(response), flush=True)
    else:
        text = args.text if args.text is not None else sys.stdin.buffer.read().decode("utf-8-sig")
        try:
            result = polish(text, args.style, vocabulary, language=args.language)
        except LanguageError as error:
            parser.error(str(error))
        sys.stdout.buffer.write((result + "\n").encode("utf8"))


if __name__ == "__main__":
    main()
