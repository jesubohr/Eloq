import math
import unittest

from .editor import polish


class EndToEnd(unittest.TestCase):
    def test_literals(self):
        for text in [
            "No, no, I meant 007.", "We had had enough.", "I like, like, three of those.",
            'She said "do not send that".', "Contact us at Admin+Q3@example.org.",
            "https://example.org/API?case=Yes&value=2", "Use git reset --hard.",
            "Please keep the 0.05% cap.", "The grace period ends on May 1.",
            "Can you see the new line of products?", "First\n\n- item one\n- item two",
            "", "  \n", "明天见。", "No one changed the plan.",
        ]:
            with self.subTest(text=text):
                self.assertEqual(polish(text, .5), text)

    def test_values_and_context(self):
        for raw, target in [
            ("my pin is zero zero one two", "My PIN is 0012."),
            ("um do not charge me more than twenty dollars and eight cents", "Do not charge me more than $20.08."),
            ("send it to alex dot lee at example dot com", "Send it to alex.lee@example.com."),
            ("open h t t p s colon slash slash example dot org slash Docs", "Open https://example.org/Docs."),
            ("we should we should go now", "We should go now."),
            ("i will send it tomorrow period new paragraph please let me know", "I will send it tomorrow.\n\nPlease let me know."),
            ("please send it to John on friday no monday", "Please send it to John on Monday."),
            ("i need to break even by next year", "I need to break even by next year."),
        ]:
            with self.subTest(text=raw):
                self.assertEqual(polish(raw, .5), target)

    def test_style(self):
        self.assertEqual(polish("hello tim can you send us the file by monday thanks jo", 1),
                         "Hello Tim,\n\nCould you please send us the file by Monday?\n\nThank you,\nJo")
        for level in [-1, 2, math.nan]:
            with self.assertRaises(ValueError):
                polish("test", level)
        for level in [0, .25, .5, .75, 1]:
            output = polish("um we can't approve the order for fifty dollars yet", level)
            self.assertIn("$50", output)
            self.assertRegex(output, "can't|cannot")

    def test_long(self):
        raw = " ".join(f"entry {i} in this report" for i in range(90))
        import re
        self.assertEqual(re.findall(r"\d+", polish(raw, .5)), re.findall(r"\d+", raw))
