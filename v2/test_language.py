import unittest

from v2.language import finish, prepare


class LanguageTests(unittest.TestCase):
    def test_addresses(self):
        for raw, expected in (
            ("email sam dot lee plus work at mail dot example dot com", "email sam.lee+work@mail.example.com"),
            ("alex underscore b at sign example dot org", "alex_b@example.org"),
            ("visit www dot example dot co dot uk slash help", "visit www.example.co.uk/help"),
            ("https colon slash slash docs dot example dot dev slash API", "https://docs.example.dev/API"),
            ("Meet at noon. Write to Ada@Example.com.", "Meet at noon. Write to Ada@Example.com."),
            ("look at the dot on the map", "look at the dot on the map"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(prepare(raw, 0), expected)

    def test_corrections(self):
        for raw, expected in (
            ("on monday no tuesday at five", "on tuesday at five"),
            ("at three, sorry, four pm", "at four pm"),
            ("meet at three no make that four", "meet at four"),
            ("send it to sam no send it to pat", "send it to pat"),
            ("one hundred make that two hundred people", "two hundred people"),
            ("there is no there there", "there is no there there"),
            ("on monday sorry on friday", "on friday"),
            ("no one knows", "no one knows"),
            ("monday or tuesday", "monday or tuesday"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(prepare(raw, 0), expected)

    def test_context(self):
        self.assertEqual(prepare("your going to need you're email", 0), "you're going to need your email")
        self.assertEqual(prepare("they was going to visit there office", 0), "they were going to visit their office")
        self.assertEqual(prepare("we should of been there", 0), "we should have been there")
        for raw in ("does he have a car", "send it to many people", "their plans are ready",
                    "its color changed", "your team is there", "I was going to go"):
            self.assertEqual(prepare(raw, 1), raw)

    def test_style(self):
        raw = "can you send me the file by friday"
        self.assertEqual(prepare(raw, 0), raw)
        self.assertEqual(prepare(raw, 1), "could you please send me the file by friday")
        self.assertEqual(prepare("can you swim", 1), "can you swim")
        self.assertEqual(finish("I’m ready. We won't move it.", 1), "I am ready. We will not move it.")
        self.assertEqual(finish("It's been a week.", 1), "It's been a week.")
        self.assertEqual(finish("Send me the file.", 1), "Please send me the file.")

    def test_email(self):
        raw = "Hi Sam, I'm available on Friday. Thanks, Alex."
        self.assertEqual(finish(raw, 0), raw)
        self.assertEqual(finish(raw, 1), "Hello Sam,\n\nI am available on Friday.\n\nThank you,\nAlex")
        self.assertEqual(prepare("hi sam can you send it", 1), "hi sam, could you please send it")


if __name__ == "__main__":
    unittest.main()
