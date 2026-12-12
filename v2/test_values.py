import unittest

from v2.values import normalize


class ValueTests(unittest.TestCase):
    def test_render(self):
        cases = {
            "Pay twenty-five dollars and five cents.": "Pay $25.05.",
            "Five dollars and ten percent": "$5 and 10%",
            "ID: zero zero one": "ID: 001",
            "One dollar one cent": "$1.01",
            "Fifty cents": "50¢",
            "Negative five dollars and two cents": "-$5.02",
            "It fell minus three point zero five percent.": "It fell -3.05%.",
            "Save thirty two per cent": "Save 32%",
            "One hundred and twenty five dollars": "$125",
            "Two million three hundred thousand and six people": "2,300,006 people",
            "Four billion five million six thousand seven hundred eighty nine": "4,005,006,789",
            "On march the twenty first at nine oh five a m.": "On March 21 at 9:05 AM.",
            "July four twenty twenty six": "July 4, 2026",
            "February twenty ninth, two thousand twenty four": "February 29, 2024",
            "Since nineteen ninety nine": "Since 1999",
            "In two thousand and seven": "In 2007",
            "At six p.m.": "At 6:00 p.m.",
            "At twelve thirty five PM": "At 12:35 PM",
            "We close at five p m.": "We close at 5:00 PM.",
            "It weighs two point five kilograms.": "It weighs 2.5 kg.",
            "Minus ten degrees Celsius": "-10 °C",
            "Sixty miles per hour": "60 mph",
            "My PIN is zero zero three oh five": "My PIN is 00305",
            "ID double zero one triple zero": "ID 001000",
            "Code one two three, then five percent.": "Code 123, then 5%.",
            "One point two million dollars": "$1.2 million",
            "May fifth": "May 5",
            "Twenty three users": "23 users",
            "In two thousand dollars": "In $2,000",
            "Minus forty": "-40",
            "Two hundred and one": "201",
        }
        for spoken, expected in cases.items():
            with self.subTest(spoken=spoken):
                self.assertEqual(normalize(spoken), expected)
                self.assertEqual(normalize(expected), expected)

    def test_preserve(self):
        for text in (
            "", "How may one help?", "I have one idea.", "one two three",
            "She scored twenty twenty.", "I may go in five minutes.",
            "$3.50, 25%, May 1, 9:00 AM", "code 0012", "2 hundred dollars",
            "one hundred 23", "January first, 2027", "February thirty", "May thirty second",
            "February twenty ninth twenty twenty three", "April thirty first",
            "March twenty twenty four", "thirteen pm", "nine sixty five am",
            "five dollars and one hundred cents", "one dollars", "one cents",
            "five to ten dollars", "between two and four percent",
            "five dollars to six dollars", "-three percent", "one hundred thousand million",
            "Point taken.", "the point of the meeting", "a one-time fee",
        ):
            with self.subTest(text=text):
                self.assertEqual(normalize(text), text)
