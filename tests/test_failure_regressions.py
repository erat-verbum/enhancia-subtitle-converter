"""Regression tests for real subtitle failure cues from source films."""
import json
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
sys.path.insert(0, ROOT)

from enhancia_subtitle_converter import converter as cs
from enhancia_subtitle_converter.text_cleanup import format_subtitle_text


def _load_jsonl(name):
    path = os.path.join(FIXTURES, name)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class FailureRegressionTests(unittest.TestCase):
    def test_consensus_cases(self):
        cases = _load_jsonl("consensus_cases.jsonl")
        self.assertTrue(cases)
        for case in cases:
            start = case["start_ms"]
            cues = [{"start": start, "end": start + 1, "text": case["qwen"]}]
            rapid = {start: case["rapid"].split("\n")}
            nocr = {start: case["nocr"].split("\n")}
            cs._repair_from_consensus(cues, rapid, nocr, case["lang"])
            self.assertEqual(
                cues[0]["text"],
                case["expected"],
                f"{case['movie']}/{case['track']} @{start}",
            )

    def test_italic_restoration_cases(self):
        cases = _load_jsonl("italic_cases.jsonl")
        self.assertTrue(cases)
        for case in cases:
            got = cs._restore_italics_text(
                case["text"], case["nocr_lines"], case["lang"]
            )
            self.assertEqual(
                got,
                case["expected"],
                f"{case['movie']}/{case['track']} @{case['start_ms']}",
            )

    def test_formatting_cases(self):
        cases = _load_jsonl("format_cases.jsonl")
        self.assertTrue(cases)
        for case in cases:
            got = format_subtitle_text(case["text"])
            self.assertEqual(
                got,
                case["expected"],
                f"{case['movie']}/{case['track']} @{case['start_ms']}",
            )

    def test_fallback_cases(self):
        cases = _load_jsonl("fallback_cases.jsonl")
        self.assertTrue(cases)
        for case in cases:
            got, issues = cs._fallback_invalid_text(
                case["bad_text"], case["nocr_lines"], case["lang"]
            )
            self.assertEqual(issues, [])
            self.assertEqual(
                got,
                case["expected"],
                f"{case['movie']}/{case['track']} @{case['start_ms']}",
            )

    def test_bitmap_cases_keep_dense_ink_orientation(self):
        try:
            import cv2
            import numpy as np
        except Exception:
            self.skipTest("cv2/numpy media dependencies are not installed")
        with open(
            os.path.join(FIXTURES, "bitmap_cases.json"), encoding="utf-8"
        ) as f:
            cases = json.load(f)
        self.assertTrue(cases)
        for case in cases:
            src = os.path.join(FIXTURES, case["bitmap"])
            bmp = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
            self.assertIsNotNone(bmp, src)
            self.assertEqual(bmp.shape, (case["height"], case["width"]), src)
            # Dense tight crops triggered the old pixel-majority inversion bug.
            self.assertLess(bmp.mean(), 128, src)
            png = cs._bitmap_to_png(bmp, cv2, np)
            out = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
            self.assertIsNotNone(out)
            self.assertEqual(
                out.shape, (case["height"] * 2 + 40, case["width"] * 2 + 40)
            )
            self.assertEqual(int(out[0, 0]), 255)
            self.assertEqual(int(out[-1, -1]), 255)
            inner = out[20:-20, 20:-20]
            self.assertLess(inner.mean(), 128, src)
            restored = cv2.resize(
                inner,
                (case["width"], case["height"]),
                interpolation=cv2.INTER_NEAREST,
            )
            self.assertTrue(np.array_equal(restored, bmp), src)


if __name__ == "__main__":
    unittest.main()
