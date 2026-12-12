import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from .editor import polish


class VocabularyTests(unittest.TestCase):
    def test_preferred_spellings(self):
        self.assertEqual(polish("i use open ai and github", vocabulary=["OpenAI", "GitHub"]),
                         "I use OpenAI and GitHub.")
        self.assertEqual(polish("Use c++ and c#.", vocabulary=["C++", "C#"]), "Use C++ and C#.")
        self.assertEqual(polish("Call groß.", vocabulary=["Groß"]), "Call Groß.")

    def test_dictionary(self):
        terms = {"a lock": "Eloq", "a lock pro": "Eloq Pro", "Eloq": "Other"}
        self.assertEqual(polish("please use A  LOCK and a lock pro", .5, terms),
                         "Please use Eloq and Eloq Pro.")
        self.assertEqual(polish("A locker and a lock.", .5, terms), "A locker and Eloq.")

    def test_cleanup(self):
        self.assertEqual(polish("um send a lock to shawn on friday", .5,
                                {"a lock": "Eloq", "shawn": "Sean"}), "Send Eloq to Sean on Friday.")
        self.assertEqual(polish("please use pie torch", .5, {"pie torch": "MyTorch"}), "Please use MyTorch.")
        self.assertEqual(polish("hi shawn can you send us the file by monday thanks jo", 1, {"shawn": "Sean"}),
                         "Hello Sean,\n\nCould you please send us the file by Monday?\n\nThank you,\nJo")

    def test_literals(self):
        text = 'Shawn wrote "shawn" to shawn@example.org.\nSee https://example.org/shawn and `shawn`'
        self.assertEqual(polish(text, .5, {"shawn": "Sean"}), text.replace("Shawn", "Sean"))

    def test_invalid_terms(self):
        for terms in ["Eloq", 1, [None], [" "], {"": "ok"}, {"word": 1}, {"word": "two\nlines"}]:
            with self.subTest(terms=terms), self.assertRaises(ValueError):
                polish("word", vocabulary=terms)

    def test_jsonl_overrides(self):
        requests = [{"text": "Call Shawn.", "vocabulary": value} for value in
                    [{"shawn": "Shaun"}, [" "], []]]
        requests.append({"text": "Call Shawn."})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "terms.json"
            path.write_text('{"shawn":"Sean"}', encoding="utf8")
            result = subprocess.run([sys.executable, "-m", __package__, "--jsonl", "--vocabulary", str(path)],
                                    input="\n".join(map(json.dumps, requests)), text=True,
                                    capture_output=True, check=True)
        rows = list(map(json.loads, result.stdout.splitlines()))
        self.assertEqual(rows[0], {"text": "Call Shaun."})
        self.assertIn("error", rows[1])
        self.assertEqual(rows[2:], [{"text": "Call Shawn."}, {"text": "Call Sean."}])
