"""Tests for post-OCR consensus flags, offline checks and bitmap verification."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
sys.path.insert(0, ROOT)

from enhancia_subtitle_converter import converter as cs
from enhancia_subtitle_converter import verification as ver
from enhancia_subtitle_converter.jobspec import JobOptions
from tests.support import require_media_deps


class StructuredConsensusTests(unittest.TestCase):
    def test_punctuation_disagreement_is_flagged_not_rewritten(self):
        text = "God damn. they're low."
        flags = ver.structured_consensus_flags(
            text,
            ["God damn, they're low."],
            ["God damn, they're low."],
            "en",
        )
        self.assertEqual([f["code"] for f in flags], ["consensus_punct"])
        self.assertIn("primary='..'", flags[0]["detail"])
        verified, review = ver.verify_flagged_cue(
            text, flags, image_png=None, lang="en"
        )
        self.assertEqual(verified, text)
        self.assertFalse(review[0]["resolved"])

    def test_punctuation_sequence_survives_noisy_secondary_words(self):
        text = "From your cushy little office. you're gonna be fucking fine!"
        flags = ver.structured_consensus_flags(
            text,
            [text],
            [
                "From your cushy little oflìce, you're gonna be fücking flne!"
            ],
            "en",
        )
        codes = [f["code"] for f in flags]
        self.assertIn("consensus_punct", codes)
        offline = ver.offline_anomaly_flags(text, lexicon=None, lang="en")
        self.assertIn("lowercase_after_punct", [f["code"] for f in offline])

    def test_case_consensus_fixes_clear_agreement_and_preserves_text(self):
        text = "(SIGHs)"
        flags = ver.structured_consensus_flags(
            text, ["(SIGHS)"], ["(SIGHS)"], "en"
        )
        case_flags = [f for f in flags if f["code"] == "case_disagreement"]
        self.assertEqual(len(case_flags), 1)
        self.assertEqual(case_flags[0]["suggested"], "upper")
        verified, review = ver.verify_flagged_cue(text, flags, lang="en")
        self.assertEqual(verified, "(SIGHS)")
        self.assertTrue(review[0]["resolved"])
        self.assertEqual(review[0]["resolution"], "case_consensus")

    def test_case_consensus_handles_secondary_letter_typo(self):
        text = "(Helicopter whirring)"
        flags = ver.structured_consensus_flags(
            text,
            ["(HELICOPTER WHIRRING)"],
            ["(HELICQPTER WHIRRING)"],
            "en",
        )
        verified, review = ver.verify_flagged_cue(text, flags, lang="en")
        self.assertEqual(verified, "(HELICOPTER WHIRRING)")
        self.assertTrue(all(f["resolved"] for f in review))

    def test_case_disagreement_between_engines_stays_unresolved(self):
        text = "Building."
        flags = ver.structured_consensus_flags(
            text, ["BUILDING."], ["Building."], "en"
        )
        case_flags = [f for f in flags if f["code"] == "case_disagreement"]
        self.assertEqual(len(case_flags), 1)
        self.assertIsNone(case_flags[0]["suggested"])
        verified, review = ver.verify_flagged_cue(text, flags, lang="en")
        self.assertEqual(verified, text)
        self.assertFalse(review[0]["resolved"])

    def test_other_punctuation_is_flagged_but_not_bitmap_rewritten(self):
        text = "Moving!"
        flags = ver.structured_consensus_flags(
            text, ["Moving!"], ["Moving*"], "en"
        )
        self.assertIn("consensus_other_punct", [f["code"] for f in flags])
        verified, review = ver.verify_flagged_cue(
            text, flags, image_png=b"not-needed", lang="en"
        )
        self.assertEqual(verified, text)
        self.assertFalse(review[0]["resolved"])


class OfflineAnomalyTests(unittest.TestCase):
    def test_lowercase_after_punctuation_and_exclusions(self):
        def codes(text):
            return [
                f["code"]
                for f in ver.offline_anomaly_flags(text, lexicon=None, lang="en")
            ]

        self.assertIn("lowercase_after_punct", codes("Daddy. look."))
        self.assertIn("lowercase_after_punct", codes("Fine! please."))
        self.assertNotIn("lowercase_after_punct", codes("Wait... you know."))
        self.assertNotIn("lowercase_after_punct", codes("the U.S. naval vessel"))
        self.assertNotIn("lowercase_after_punct", codes("C.I.A. operative"))
        self.assertNotIn("lowercase_after_punct", codes("Good. Next."))

    def test_mixed_case_caption_flag_is_narrow(self):
        def flags(text):
            return ver.offline_anomaly_flags(text, lexicon=None, lang="en")

        self.assertIn("mixed_case_caption", [f["code"] for f in flags("(SIGHs)")])
        self.assertIn(
            "mixed_case_caption",
            [f["code"] for f in flags("(CLEARs THROAT)")],
        )
        self.assertNotIn(
            "mixed_case_caption", [f["code"] for f in flags("(SIGHS)")]
        )
        self.assertNotIn(
            "mixed_case_caption",
            [f["code"] for f in flags("(HELICOPTER WHIRRING)")],
        )
        self.assertNotIn("mixed_case_caption", [f["code"] for f in flags("NODs on!")])

    def test_unknown_word_uses_loaded_offline_lexicon(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "words.txt"
            path.write_text(
                "# comment\nhello\nworld\nburning\nthe\n", encoding="utf-8"
            )
            lexicon = ver.load_offline_lexicon(path)
            self.assertIsNotNone(lexicon)
            self.assertIn("burning", lexicon)
            flags = ver.offline_anomaly_flags(
                "Hello buning world.", lexicon=lexicon, lang="en"
            )
            unknown = [f for f in flags if f["code"] == "unknown_word"]
            self.assertEqual(len(unknown), 1)
            self.assertIn("buning", unknown[0]["detail"])
            self.assertEqual(unknown[0]["token_index"], 1)

            # Capitalized words/names are not flagged, and other languages skip.
            self.assertFalse(
                [
                    f
                    for f in ver.offline_anomaly_flags(
                        "Buning world.", lexicon=lexicon, lang="en"
                    )
                    if f["code"] == "unknown_word"
                ]
            )
            self.assertFalse(
                [
                    f
                    for f in ver.offline_anomaly_flags(
                        "buning", lexicon=lexicon, lang="da"
                    )
                    if f["code"] == "unknown_word"
                ]
            )
        self.assertIsNone(ver.load_offline_lexicon("/no/such/dictionary/file"))


class RereadVerificationTests(unittest.TestCase):
    def setUp(self):
        self.lexicon = frozenset(
            {"a", "fire", "burning", "out", "of", "control", "neighing"}
        )

    def test_unknown_word_reread_accepts_only_valid_targeted_fix(self):
        text = "a fire buning out of control"
        flags = ver.offline_anomaly_flags(text, lexicon=self.lexicon, lang="en")
        calls = []

        def reread(png):
            calls.append(png)
            return {"text": "a fire burning out of control", "issues": []}

        new, review = ver.verify_flagged_cue(
            text,
            flags,
            image_png=b"image",
            lexicon=self.lexicon,
            reread=reread,
            lang="en",
        )
        self.assertEqual(new, "a fire burning out of control")
        self.assertEqual(calls, [b"image"])
        unknown = [f for f in review if f["code"] == "unknown_word"][0]
        self.assertTrue(unknown["resolved"])
        self.assertEqual(unknown["resolution"], "targeted_reread")

    def test_reread_rejects_unrelated_changes_and_invalid_outputs(self):
        text = "a fire buning out of control"
        flags = ver.offline_anomaly_flags(text, lexicon=self.lexicon, lang="en")

        bad_outputs = [
            {"text": "a fire burning off control", "issues": []},
            {"text": "a fire burning out of control now", "issues": []},
            {"text": "**bold**", "issues": []},
            {"text": "a fire burning out of control", "issues": ["residual_wrapper"]},
            {"text": "a fire buning out of control", "issues": []},
        ]
        for result in bad_outputs:
            with self.subTest(result=result):
                new, review = ver.verify_flagged_cue(
                    text,
                    [dict(f) for f in flags],
                    image_png=b"image",
                    lexicon=self.lexicon,
                    reread=lambda _png, r=result: r,
                    lang="en",
                )
                self.assertEqual(new, text)
                self.assertFalse(review[0]["resolved"])

    def test_unresolved_case_reread_requires_same_letters(self):
        flags = [
            {
                "code": "case_disagreement",
                "detail": "primary='Neighing'",
                "token_index": 0,
                "suggested": None,
                "resolved": False,
                "resolution": "",
            }
        ]
        new, review = ver.verify_flagged_cue(
            "Neighing",
            flags,
            image_png=b"image",
            lexicon=self.lexicon,
            reread=lambda _png: {"text": "NEIGHING", "issues": []},
            lang="en",
        )
        self.assertEqual(new, "NEIGHING")
        self.assertTrue(review[0]["resolved"])
        self.assertEqual(review[0]["resolution"], "targeted_reread")

    def test_no_reread_without_image_or_callback(self):
        text = "a fire buning out of control"
        flags = ver.offline_anomaly_flags(text, lexicon=self.lexicon, lang="en")
        calls = []
        new, review = ver.verify_flagged_cue(
            text,
            flags,
            image_png=None,
            lexicon=self.lexicon,
            reread=lambda png: calls.append(png) or {"text": "x", "issues": []},
            lang="en",
        )
        self.assertEqual(new, text)
        self.assertEqual(calls, [])
        self.assertFalse(review[0]["resolved"])


class BitmapVerificationTests(unittest.TestCase):
    def _fixture_cases(self):
        with open(
            os.path.join(FIXTURES, "verification_bitmap_cases.json"),
            encoding="utf-8",
        ) as fh:
            return json.load(fh)

    def test_fixture_bitmaps_detect_punctuation_and_fix_cues(self):
        require_media_deps(self)
        cases = self._fixture_cases()
        self.assertGreaterEqual(len(cases), 34)
        for case in cases:
            label = case.get("id", case.get("cue"))
            with self.subTest(case=label):
                path = os.path.join(FIXTURES, "bitmaps", case["image"])
                png = Path(path).read_bytes()
                got = ver.detect_bitmap_punctuation(png)
                self.assertEqual(got, case["expected_punctuation"])
                if not case.get("verify", True):
                    continue
                flags = [
                    {
                        "code": "consensus_punct",
                        "detail": "test",
                        "candidates": [case["expected_punctuation"]],
                        "resolved": False,
                        "resolution": "",
                    }
                ]
                new, review = ver.verify_flagged_cue(
                    case["before_text"],
                    flags,
                    image_png=png,
                    lang="en",
                )
                self.assertEqual(new, case["after_text"])
                self.assertTrue(review[0]["resolved"])
                self.assertEqual(
                    review[0]["resolution"], "bitmap_punctuation"
                )

    def test_bitmap_count_mismatch_leaves_text_unchanged(self):
        require_media_deps(self)
        case = self._fixture_cases()[0]
        png = Path(
            os.path.join(FIXTURES, "bitmaps", case["image"])
        ).read_bytes()
        flags = [
            {
                "code": "consensus_punct",
                "detail": "test",
                "resolved": False,
                "resolution": "",
            }
        ]
        new, review = ver.verify_flagged_cue(
            "Daddy.", flags, image_png=png, lang="en"
        )
        self.assertEqual(new, "Daddy.")
        self.assertFalse(review[0]["resolved"])

    def test_bitmap_verifier_handles_missing_or_bad_images(self):
        self.assertIsNone(ver.detect_bitmap_punctuation(None))
        self.assertIsNone(ver.detect_bitmap_punctuation(b"not a png"))
        flags = [
            {
                "code": "consensus_punct",
                "detail": "test",
                "resolved": False,
                "resolution": "",
            }
        ]
        new, review = ver.verify_flagged_cue(
            "Daddy. look.", flags, image_png=b"not a png", lang="en"
        )
        self.assertEqual(new, "Daddy. look.")
        self.assertFalse(review[0]["resolved"])

    def test_bitmap_change_must_be_supported_by_a_secondary_engine(self):
        from unittest import mock

        flags = [
            {
                "code": "consensus_punct",
                "detail": "test",
                "candidates": [",."],
                "resolved": False,
                "resolution": "",
            }
        ]
        # A bitmap reading that matches neither the primary nor a secondary
        # engine is ignored instead of creating an unsupported edit.
        with mock.patch.object(
            ver, "detect_bitmap_punctuation", return_value=".,"
        ):
            new, review = ver.verify_flagged_cue(
                "Daddy. look.",
                flags,
                image_png=b"fake",
                lang="en",
            )
        self.assertEqual(new, "Daddy. look.")
        self.assertFalse(review[0]["resolved"])

    def test_real_native_scale_wide_fixture(self):
        cv2, np = require_media_deps(self)
        case = next(c for c in self._fixture_cases() if c["cue"] == 1444)
        path = os.path.join(FIXTURES, "bitmaps", case["image"])
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        self.assertLess(img.shape[1], 600)
        self.assertEqual(
            ver.detect_bitmap_punctuation(Path(path).read_bytes()), ",.."
        )

    def test_bitmap_verifier_normalizes_native_size_bitmap(self):
        cv2, np = require_media_deps(self)
        case = self._fixture_cases()[0]
        img = cv2.imread(
            os.path.join(FIXTURES, "bitmaps", case["image"]),
            cv2.IMREAD_GRAYSCALE,
        )
        inner = img[20:-20, 20:-20]
        h, w = inner.shape
        small = cv2.resize(
            inner, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST
        )
        canvas = np.full((small.shape[0] + 40, small.shape[1] + 40), 255, dtype=np.uint8)
        canvas[20:-20, 20:-20] = small
        ok, encoded = cv2.imencode(".png", canvas)
        self.assertTrue(ok)
        self.assertEqual(
            ver.detect_bitmap_punctuation(encoded.tobytes()),
            case["expected_punctuation"],
        )


class FinalizeCueIntegrationTests(unittest.TestCase):
    def test_finalize_cue_runs_case_verification_and_respects_opt_out(self):
        cues = {
            1000: ["(SIGHS)"],
        }
        cue = cs._finalize_cue(
            1000, 2000, "(SIGHs)", [], "en", JobOptions(), cues, cues
        )
        self.assertEqual(cue["text"], "(SIGHS)")
        self.assertTrue(cue["review"][0]["resolved"])

        cue = cs._finalize_cue(
            1000,
            2000,
            "(SIGHs)",
            [],
            "en",
            JobOptions(no_consensus=True),
            cues,
            cues,
        )
        self.assertEqual(cue["text"], "(SIGHs)")
        self.assertNotIn("review", cue)

    def test_finalize_cue_uses_lexicon_and_focused_reread(self):
        lexicon = frozenset(
            {"a", "fire", "burning", "out", "of", "control"}
        )
        calls = []

        def reread(png):
            calls.append(png)
            return {"text": "a fire burning out of control", "issues": []}

        cue = cs._finalize_cue(
            1000,
            2000,
            "a fire buning out of control",
            [],
            "en",
            JobOptions(),
            {},
            {},
            image_png=b"cue-image",
            lexicon=lexicon,
            reread=reread,
        )
        self.assertEqual(cue["text"], "a fire burning out of control")
        self.assertEqual(calls, [b"cue-image"])
        self.assertTrue(any(f["resolved"] for f in cue["review"]))

    def test_finalize_cue_bitmap_punctuation_with_media_deps(self):
        require_media_deps(self)
        with open(
            os.path.join(FIXTURES, "verification_bitmap_cases.json"),
            encoding="utf-8",
        ) as fh:
            case = json.load(fh)[0]
        png = Path(
            os.path.join(FIXTURES, "bitmaps", case["image"])
        ).read_bytes()
        lines = {1000: ["Daddy, look."]}
        cue = cs._finalize_cue(
            1000,
            2000,
            "Daddy. look.",
            [],
            "en",
            JobOptions(),
            lines,
            lines,
            image_png=png,
        )
        self.assertEqual(cue["text"], "Daddy, look.")
        self.assertTrue(cue["review"])
        self.assertTrue(all(f["resolved"] for f in cue["review"]))


if __name__ == "__main__":
    unittest.main()
