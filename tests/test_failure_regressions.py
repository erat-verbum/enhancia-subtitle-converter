"""Regression tests for real subtitle failure cues from source films."""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
sys.path.insert(0, ROOT)

from enhancia_subtitle_converter import converter as cs
from enhancia_subtitle_converter import verification as ver
from enhancia_subtitle_converter.text_cleanup import format_subtitle_text
from tests.support import require_media_deps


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

    def test_verification_bitmap_cases(self):
        require_media_deps(self)
        with open(
            os.path.join(FIXTURES, "verification_bitmap_cases.json"),
            encoding="utf-8",
        ) as f:
            cases = json.load(f)
        self.assertTrue(cases)
        for case in cases:
            path = os.path.join(FIXTURES, "bitmaps", case["image"])
            with open(path, "rb") as fh:
                png = fh.read()
            got = ver.detect_bitmap_punctuation(png)
            self.assertEqual(
                got,
                case["expected_punctuation"],
                f"cue {case.get('id', case.get('cue'))}",
            )
            flags = [
                {
                    "code": "consensus_punct",
                    "detail": "fixture",
                    "candidates": [case["expected_punctuation"]],
                    "resolved": False,
                    "resolution": "",
                }
            ]
            if not case.get("verify", True):
                continue
            text, review = ver.verify_flagged_cue(
                case["before_text"], flags, image_png=png, lang="en"
            )
            label = case.get("id", case.get("cue"))
            self.assertEqual(text, case["after_text"], f"cue {label}")
            self.assertTrue(review[0]["resolved"], f"cue {label}")
            self.assertEqual(
                review[0]["resolution"], "bitmap_punctuation"
            )

    def test_bitmap_cases_preserve_ink_orientation_and_scaling(self):
        cv2, np = require_media_deps(self)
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
            ink_fraction = float((bmp < 128).mean())
            self.assertAlmostEqual(
                ink_fraction, case["ink_fraction"], delta=0.002, msg=src
            )
            dense = bmp.mean() < 128
            if dense:
                self.assertLess(bmp.mean(), 128, src)
            else:
                self.assertGreater(bmp.mean(), 128, src)
            scale = 2 if max(case["height"], case["width"]) * 2 <= 1024 else 1
            self.assertEqual(scale, case.get("expected_scale", scale))

            png = cs._bitmap_to_png(bmp, cv2, np)
            out = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
            self.assertIsNotNone(out)
            self.assertEqual(
                out.shape,
                (case["height"] * scale + 40, case["width"] * scale + 40),
                src,
            )
            self.assertTrue((out[:20, :] == 255).all(), src)
            self.assertTrue((out[-20:, :] == 255).all(), src)
            self.assertTrue((out[:, :20] == 255).all(), src)
            self.assertTrue((out[:, -20:] == 255).all(), src)
            inner = out[20:-20, 20:-20]
            self.assertAlmostEqual(float(inner.mean()), float(bmp.mean()), delta=0.01)
            if scale == 2:
                restored = cv2.resize(
                    inner,
                    (case["width"], case["height"]),
                    interpolation=cv2.INTER_NEAREST,
                )
            else:
                restored = inner
            self.assertTrue(np.array_equal(restored, bmp), src)

    def test_vobsub_fixture_decodes_to_bitmap_fixtures_and_subset(self):
        cv2, np = require_media_deps(self)
        idx = os.path.join(
            FIXTURES, "vobsub", "castle_in_the_sky_1986_03_eng_subset.idx"
        )
        sub = idx[:-4] + ".sub"
        _header, entries = cs._read_idx_entries(idx)
        expected_times = [
            (33320, 35516),
            (386760, 388910),
            (570720, 573075),
        ]
        self.assertEqual([start for start, _pos in entries], [t[0] for t in expected_times])
        images = cs._read_vobsub_images(idx, sub)
        self.assertEqual([(start, end) for start, end, _png in images], expected_times)

        with open(
            os.path.join(FIXTURES, "bitmap_cases.json"), encoding="utf-8"
        ) as f:
            cases = {
                case["start_ms"]: case for case in json.load(f)
            }
        for start, _end, png in images:
            case = cases[start]
            raw = cv2.imread(os.path.join(FIXTURES, case["bitmap"]), cv2.IMREAD_GRAYSCALE)
            expected_png = cs._bitmap_to_png(raw, cv2, np)
            got = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
            expected = cv2.imdecode(
                np.frombuffer(expected_png, np.uint8), cv2.IMREAD_GRAYSCALE
            )
            self.assertTrue(np.array_equal(got, expected), start)

        with tempfile.TemporaryDirectory() as tmp:
            subset_idx = cs._write_idx_subset(idx, [1], tmp, "one")
            subset_images = cs._read_vobsub_images(
                subset_idx, subset_idx[:-4] + ".sub"
            )
            self.assertEqual(
                [(start, end) for start, end, _png in subset_images],
                [(386760, 388910)],
            )


if __name__ == "__main__":
    unittest.main()
