"""Unit tests for converter pipeline helpers."""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from enhancia_subtitle_converter import converter as cs

class Tests(unittest.TestCase):
    def test_italic_spacing_preserved(self):
        # No spaces introduced around tags or before punctuation.
        out = cs._restore_italics_text(
            "El <i>New York Evening Post</i>, se refirió a",
            ["El <i>New York Evening Post</i>, se refirió a"],
            "es",
        )
        assert out == "El <i>New York Evening Post,</i> se refirió a", repr(out)
        assert " ," not in out and "El<i>" not in out and " i>" not in out

    def test_italic_single_line_from_two_nocr_lines(self):
        out = cs._restore_italics_text(
            'HENRY: "The cannon thundered in the South',
            ['HENRY: <i>"The cannon', "thundered in the South</i>"],
            "en",
        )
        assert out == 'HENRY: <i>"The cannon thundered in the South</i>', repr(out)

    def test_italic_punctuation_and_whole_cue(self):
        out = cs._restore_italics_text(
            "Hyperion? Have you read it?",
            ["<i>Hyperion?</i> Have you read it?"],
            "en",
        )
        assert out == "<i>Hyperion?</i> Have you read it?", repr(out)
        out = cs._restore_italics_text(
            "[ Pazu ] What is this?",
            ["<i>[ Pazu ]</i> What is this?"],
            "en",
        )
        assert out == "<i>[ Pazu ]</i> What is this?", repr(out)

    def test_italic_wraps_each_line_balanced(self):
        out = cs._restore_italics_text(
            "One line\nsecond line",
            ["<i>One line</i>", "<i>second line</i>"],
            "en",
        )
        assert out == "<i>One line</i>\n<i>second line</i>", repr(out)
        for line in out.split("\n"):
            assert line.count("<i>") == line.count("</i>")
        assert out.replace("<i>", "").replace("</i>", "") == "One line\nsecond line"

    def test_italics_skipped_for_greek_and_no_flags(self):
        assert cs._restore_italics_text("Καλημέρα", ["<i>Καλημέρα</i>"], "el") == "Καλημέρα"
        assert cs._restore_italics_text("plain text", ["plain text"], "en") == "plain text"

    def test_nocr_timestamp_alignment_tolerates_rounding(self):
        nocr = {999: ["a"], 1999: ["b"], 5000: ["far"]}
        got = cs._match_nocr_lines(nocr, [1000, 2000, 3000])
        assert got == {1000: ["a"], 2000: ["b"]}, got

    def test_nocr_spacing_and_punctuation_quirks(self):
        out = cs._restore_italics_text(
            "- Huh?\n- [ growls ]",
            ["- Huh?", "<i>-[ growls ]</i>"],
            "en",
        )
        assert out == "- Huh?\n<i>- [ growls ]</i>", repr(out)

        out = cs._restore_italics_text(
            "[ Dola ] We all did something",
            ["<i>[ Dola</i> ]We all did something"],
            "en",
        )
        assert out == "<i>[ Dola ]</i> We all did something", repr(out)

        out = cs._restore_italics_text(
            "[ Pazu and Sheeta ]Whoa!",
            ["<i>[ Pazu and Sheeta</i> ]Whoa!"],
            "en",
        )
        assert out == "<i>[ Pazu and Sheeta ]</i> Whoa!", repr(out)

        out = cs._restore_italics_text(
            "- ¿Adónde vas?",
            ["<i>-ë</i> Adónde vas?"],
            "es",
        )
        assert out == "- ¿Adónde vas?", repr(out)

    def test_replace_italics_requires_similar_word(self):
        assert cs._restore_italics_text("A ring.", ["<i>k</i> ring."], "en") == "A ring."
        out = cs._restore_italics_text("Il est là", ["<i>ll</i> est <i>lä</i>"], "fr")
        assert out == "<i>Il</i> est <i>là</i>", repr(out)
        out = cs._restore_italics_text(
            "take care of me, Gerger?",
            ["<i>take care of *, Gerger?</i>"],
            "en",
        )
        assert out == "<i>take care of me, Gerger?</i>", repr(out)

    def test_align_cue_starts_preserves_duration(self):
        cues = [
            {"start": 999, "end": 1999},
            {"start": 5000, "end": 6000},
        ]
        cs._align_cue_starts(cues, [(1000, 0), (5000, 0)], "test")
        assert cues[0] == {"start": 1000, "end": 2000}, cues[0]
        assert cues[1] == {"start": 5000, "end": 6000}, cues[1]

    def test_consensus_repair_fixes_agreed_ocr_slips(self):
        cues = [{"start": 1000, "end": 2000, "text": "LESTRATE: Step lively."}]
        rapid = {1000: ["LESTRADE:", "Step lively."]}
        nocr = {1000: ["LESTRADE:", "Step lively."]}
        repaired = cs._repair_from_consensus(cues, rapid, nocr, "en")
        assert repaired == 1, repaired
        assert cues[0]["text"] == "LESTRADE: Step lively.", cues[0]

        cues = [{"start": 1000, "end": 2000, "text": "<i>LESTRATE</i>"}]
        repaired = cs._repair_from_consensus(
            cues, {1000: ["<i>LESTRADE</i>"]}, {1000: ["LESTRADE"]}, "en"
        )
        assert repaired == 1 and cues[0]["text"] == "<i>LESTRADE</i>", cues[0]

    def test_consensus_repair_skips_confusable_and_unsupported_changes(self):
        # I/l confusion: Qwen is right, both classical engines are wrong.
        cues = [{"start": 1000, "end": 2000, "text": "Io e Mary da soli."}]
        rapid = {1000: ["lo e Mary da soli."]}
        nocr = {1000: ["lo e Mary da soli."]}
        assert cs._repair_from_consensus(cues, rapid, nocr, "it") == 0
        assert cues[0]["text"] == "Io e Mary da soli."

        # Icelandic thorn/eth must not be overwritten by lookalike OCR output.
        cues = [{"start": 1000, "end": 2000, "text": "Þú ert góður."}]
        rapid = {1000: ["Pú ert góður."]}
        nocr = {1000: ["Pü ert góður."]}
        assert cs._repair_from_consensus(cues, rapid, nocr, "is") == 0

        # Disagreement between the two check engines leaves Qwen unchanged.
        cues = [{"start": 1000, "end": 2000, "text": "LESTRATE: Step lively."}]
        rapid = {1000: ["LESTRADE:", "Step lively."]}
        nocr = {1000: ["LESTRATE:", "Step lively."]}
        assert cs._repair_from_consensus(cues, rapid, nocr, "en") == 0

    def test_consensus_repair_handles_splits_merges_and_icelandic(self):
        # nOCR splitting another word must not block repairing Hjælp -> Hjalp.
        cues = [{"start": 1000, "end": 2000, "text": "Jeg er nysgerrig. Hjælp De Blackwood."}]
        rapid = {1000: ["Jeg er nysgerrig. Hjalp De Blackwood."]}
        nocr = {1000: ['Jeg er nysge"ig. Hjalp De Blackwood.']}
        assert cs._repair_from_consensus(cues, rapid, nocr, "da") == 1
        assert cues[0]["text"] == "Jeg er nysgerrig. Hjalp De Blackwood."

        # Merge and split corrections preserve the agreed surface spacing.
        cues = [{"start": 1000, "end": 2000, "text": "Dom pap. Onde mennesker."}]
        assert cs._repair_from_consensus(
            cues, {1000: ["Dompap. Onde mennesker."]}, {1000: ["Dompap. Onde mennesker."]}, "no"
        ) == 1
        assert cues[0]["text"] == "Dompap. Onde mennesker."

        cues = [{"start": 1000, "end": 2000, "text": "Herää! Kuuletkyllä, senkin."}]
        assert cs._repair_from_consensus(
            cues, {1000: ["Herää! Kuulet kyllä, senkin."]}, {1000: ["Herää! Kuulet kyllä, senkin."]}, "fi"
        ) == 1
        assert cues[0]["text"] == "Herää! Kuulet kyllä, senkin."

        # Prefer nOCR's spacing when RapidOCR joined the words.
        cues = [{"start": 1000, "end": 2000, "text": "nú verðum við teknið í gegn."}]
        assert cs._repair_from_consensus(
            cues, {1000: ["nú verðum við teknirígegn."]}, {1000: ["nú verðum við teknir í gegn."]}, "is"
        ) == 1
        assert cues[0]["text"] == "nú verðum við teknir í gegn."

        # Split-token repair works even when nOCR split the joined word differently.
        cues = [{"start": 1000, "end": 2000, "text": "Jeg håber ikke, jeg forstyr rer."}]
        rapid = {1000: ["Jeg håber ikke, jeg forstyrrer."]}
        nocr = {1000: ['Jeg håber ikke. jeg forsty"er.']}
        assert cs._repair_from_consensus(cues, rapid, nocr, "da") == 1
        assert cues[0]["text"] == "Jeg håber ikke, jeg forstyrrer."

        # Icelandic thorn is restored from Qwen when the check engines got the rest.
        cues = [{"start": 1000, "end": 2000, "text": "Ef þú þarf nátt hana ennþá."}]
        rapid = {1000: ["Ef þú parfnast hans ennþá."]}
        assert cs._repair_from_consensus(cues, rapid, rapid, "is") == 1
        assert cues[0]["text"] == "Ef þú þarfnast hans ennþá.", cues[0]

    def test_bitmap_to_png_does_not_invert_ink(self):
        try:
            import cv2
            import numpy as np
        except Exception:  # pragma: no cover - optional media deps outside tools/venv
            self.skipTest("cv2/numpy media dependencies are not installed")
        # Bold crop with >50% ink used to trigger a global inversion bug.
        bmp = np.full((24, 120), 255, dtype=np.uint8)
        bmp[4:20, 10:110] = 0
        png = cs._bitmap_to_png(bmp, cv2, np)
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert img is not None
        assert img.shape == (24 * 2 + 40, 120 * 2 + 40), img.shape
        assert img[20 + 8, 20 + 20] == 0, img[20 + 8, 20 + 20]
        assert img[0, 0] == 255, img[0, 0]

    def test_nocr_fallback_for_invalid_text(self):
        text, issues = cs._fallback_invalid_text(
            "Allvarligt. Det här ansiktet är\nvackert format. Skönhet är en börd<sup>a</sup>.",
            ["Allvarligt. Det här ansiktet är", "vackert format. Skönhet är en börda."],
            "sv",
        )
        assert issues == [], issues
        assert text == "Allvarligt. Det här ansiktet är\nvackert format. Skönhet är en börda."

        long_bad = "<i>ja järjestelmä- ja järjestelmä-</i>\n" * 10
        text, issues = cs._fallback_invalid_text(
            long_bad,
            ["<i>ja jäger-teknologia", "on huippuarvokasta.</i>"],
            "fi",
        )
        assert issues == [], issues
        assert text == "<i>ja jäger-teknologia on huippuarvokasta.</i>", repr(text)

        valid = "This is already correct."
        text, issues = cs._fallback_invalid_text(
            valid, ["Something else entirely."], "en"
        )
        assert text == valid and issues == []


if __name__ == "__main__":
    unittest.main()
