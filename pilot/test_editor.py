import math
import unittest

from .runtime import polish


class EditorTests(unittest.TestCase):
    def test_style(self):
        raw = "um we can't confirm the order yet"
        self.assertEqual(polish(raw, 0), "We can't confirm the order yet")
        self.assertEqual(polish(raw, 0.5), "We can't confirm the order yet.")
        self.assertEqual(polish(raw, 1), "We cannot confirm the order yet.")
        for level in [-0.1, 1.1, math.nan]:
            with self.assertRaises(ValueError):
                polish(raw, level)

    def test_protected_words(self):
        for text in ["My code is zero zero seven.", "I had had enough.",
                     "I like, like, three of those.", "Do not send $3.05.",
                     "Try https://example.org/A?q=2 today.", "Email li@example.net.",
                     "We must not go.", "No, no, wait.", "", "a\nb", "  "]:
            for style in [0, 0.25, 0.5, 0.75, 1]:
                with self.subTest(text=text, style=style):
                    self.assertEqual(polish(text, style), text)

    def test_money(self):
        self.assertEqual(polish("uh pay ten dollars and three cents", 0.5), "Pay $10.03.")
        self.assertIn("euros and ten cents", polish("pay forty euros and ten cents", 0.5))
