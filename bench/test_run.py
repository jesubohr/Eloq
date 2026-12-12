import unittest
import run


class BenchmarkTests(unittest.TestCase):
    def test_references(self):
        rows = list(run.cases())
        for style in (0, .5, 1):
            group = [row for row in rows if row[1] == style]
            self.assertGreaterEqual(len(group), 12)
            self.assertTrue({"clean", "asr"} <= {row[2] for row in group})
        for index, _, kind, text, literals, refs in rows:
            self.assertEqual(kind == "clean", text in refs)
            for ref in refs:
                self.assertEqual(run.missing(ref, literals), [], index)

    def test_literals(self):
        for literal, output in [("not", "notice"), ("Jo", "Joe"), ("$19.05", "$19.050"),
                                ("007", "1007"), ("https://x.org", "https://xXorg")]:
            self.assertEqual(run.missing(output, [literal]), [literal])

    def test_identity(self):
        stats, failures = run.benchmark(run.resolve("identity"), 3)
        self.assertEqual(stats["exact"], stats["clean"])
        self.assertEqual(stats["calls"], stats["cases"] * 3)
        self.assertEqual(len(failures), stats["cases"] - stats["exact"])

    def test_plugin(self):
        self.assertEqual(run.resolve("bench.run:rules")("um call Jo", .5), "Call Jo.")
        with self.assertRaises(TypeError):
            run.benchmark(lambda text, style: None, 1)

    def test_percentiles(self):
        self.assertEqual(run.latency(range(100000, 0, -1000)), dict(p50=50, p95=95, p99=99))


if __name__ == "__main__":
    unittest.main()
