import unittest

from pilot.normalize import normalize


class NormalizeTests(unittest.TestCase):
    def test_render(self):
        cases = {
            "It costs one dollar.": "It costs $1.",
            "Pay twenty five dollars and five cents.": "Pay $25.05.",
            "Two dollars and one cent": "$2.01",
            "Fifty cents": "50¢",
            "Save thirty two percent!": "Save 32%!",
            "On march the twenty first at nine oh five am.":
                "On March 21 at 9:05 AM.",
            "At six p.m.": "At 6:00 p.m.",
            "February twenty ninth": "February 29",
            "July four": "July 4",
            "At twelve thirty five PM": "At 12:35 PM",
            "We close at five pm.": "We close at 5:00 PM.",
            "Ten dollars, plus tax at six percent.": "$10, plus tax at 6%.",
        }
        for spoken, written in cases.items():
            with self.subTest(spoken=spoken):
                self.assertEqual(normalize(spoken), written)
                self.assertEqual(normalize(written), written)

    def test_preserve(self):
        for text in (
            "I may go in five minutes.",
            "How may one help?",
            "$3.50, 25%, May 1, 9:00 AM",
            "one hundred and twenty five dollars",
            "two thousand three hundred dollars",
            "three point five percent",
            "minus twenty five percent",
            "negative five dollars and two cents",
            "-three percent",
            "five to ten dollars",
            "between two and four percent",
            "five dollars to six dollars",
            "April thirty first",
            "February thirty",
            "May thirty second",
            "March twenty twenty four",
            "January first, 2027",
            "thirteen pm",
            "nine sixty five am",
            "five dollars and one hundred cents",
            "twenty-five dollars",
            "one dollars",
        ):
            with self.subTest(text=text):
                self.assertEqual(normalize(text), text)
