"""Command-line entry point for one edit or a resident JSON Lines process."""
import argparse
import json
import sys

from .editor import polish


def main():
    parser = argparse.ArgumentParser(description="Eloq polishes US English speech transcripts locally.")
    parser.add_argument("text", nargs="?", help="Read standard input if omitted.")
    parser.add_argument("--style", type=float, default=.5)
    parser.add_argument("--jsonl", action="store_true", help="Keep the models resident between requests.")
    args = parser.parse_args()
    if not 0 <= args.style <= 1:
        parser.error("--style must be between 0 and 1")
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
                response = {"text": polish(text, style)}
            except (KeyError, TypeError, ValueError):
                response = {"error": "Expected a text string and a numeric style from 0 to 1."}
            print(json.dumps(response), flush=True)
    else:
        text = args.text if args.text is not None else sys.stdin.buffer.read().decode("utf-8-sig")
        sys.stdout.buffer.write((polish(text, args.style) + "\n").encode("utf8"))


if __name__ == "__main__":
    main()
