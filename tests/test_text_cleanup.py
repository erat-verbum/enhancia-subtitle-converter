"""Unit and raw-output regression tests for text_cleanup."""
import glob
import json
import os
import re
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from enhancia_subtitle_converter.text_cleanup import (
    clean_cue,
    decode_model_output,
    format_subtitle_text,
    sanitize_transport,
    validate_subtitle_text,
)

class Tests(unittest.TestCase):
    def test_sanitize_transport(self):
        raw = "\ufeff  Hello\u200b  world \r\n\tline\u00a02\x00 here \r\n\r\n\r\n"
        out = sanitize_transport(raw)
        assert out == "Hello world\nline 2 here", repr(out)
        assert sanitize_transport("e\u0301") == "\u00e9"
        assert "\ufffd" in sanitize_transport("bad \ufffd")

    def test_decode_qwen_identity(self):
        assert decode_model_output("qwen3vl_8b", "Hello <i>world</i>.\nNext") == \
            "Hello <i>world</i>.\nNext"

    def test_decode_dots(self):
        raw = "**ERNEST:** Fine.\n\n- *Turn it clockwise.*\n- [ *Morse code* ]\n# Heading"
        out = decode_model_output("dots_ocr", raw)
        assert "**" not in out and "*" not in out
        assert "ERNEST: Fine." in out
        assert "- <i>Turn it clockwise.</i>" in out
        assert "- [ <i>Morse code</i> ]" in out
        assert "Heading" in out
        raw2 = "*Running scared\nwith what little\n*"
        assert decode_model_output("dots_ocr", raw2) == \
            "<i>Running scared\nwith what little</i>"

    def test_decode_mineru(self):
        assert decode_model_output("mineru25_pro", "writing team and \\( I \\)") == \
            "writing team and I"
        assert decode_model_output("mineru2.5-pro", "x \\[ y \\]") == "x y"
        # Non-delimiter LaTeX commands are not decoded (validator flags if present).
        assert "\\alpha" in decode_model_output("mineru25_pro", "\\alpha")

    def test_decode_olmocr(self):
        raw = "---\nprimary_language: en\nis_rotation_valid: True\n---\nNå."
        assert decode_model_output("olmocr2_7b", raw) == "Nå."
        yaml_only = "---\nprimary_language: no\nis_rotation_valid: True\n---"
        assert decode_model_output("olmocr2_7b", yaml_only) == ""
        # Strict: malformed/unclosed front matter is not stripped.
        bad = "---\nprimary_language: en\nnot closed"
        assert decode_model_output("olmocr2_7b", bad) == bad

    def test_decode_lighton(self):
        raw = "<think>\n\n</think>\n\n```\nsont désespérés.\n```"
        assert decode_model_output("lightonocr3_4b", raw) == "sont désespérés."
        assert decode_model_output("LightOnOCR-3-4B", raw) == "sont désespérés."
        raw2 = "<think>reasoning</think>\nHello\n"
        assert decode_model_output("lightonocr3_0.8b", raw2) == "Hello"

    def test_model_name_aliases(self):
        assert decode_model_output("Qwen3-VL-8B-Instruct", "x") == "x"
        assert decode_model_output("MinerU2.5-Pro", "x") == "x"
        assert decode_model_output("dots.ocr", "x") == "x"
        assert decode_model_output("olmOCR-2-7B", "x") == "x"

    def test_decode_rejects_unknown(self):
        for bad in ("glm_ocr", "qwen3vl_4b", "chandra_ocr_2", "unknown"):
            try:
                decode_model_output(bad, "x")
            except ValueError:
                pass
            else:
                raise AssertionError(f"expected ValueError for {bad}")

    def test_format_joins_soft_wraps_and_balances(self):
        out = format_subtitle_text(
            "This is a fairly long subtitle line that should be wrapped nicely"
        )
        lines = out.split("\n")
        assert len(lines) == 2
        assert all(len(ln) <= 42 for ln in lines)
        assert abs(len(lines[0]) - len(lines[1])) <= 12
        assert " ".join(lines) == \
            "This is a fairly long subtitle line that should be wrapped nicely"

        # Visual wrap inside one sentence is joined, then re-wrapped.
        out = format_subtitle_text("He said Mom was ugly.\nNow go get him.")
        assert out == "He said Mom was ugly. Now go get him."

    def test_format_preserves_semantic_breaks(self):
        assert format_subtitle_text("- Punch him.\n\n- You got it.") == \
            "- Punch him.\n- You got it."
        assert format_subtitle_text("ERNEST: Fine.") == "ERNEST: Fine."
        assert format_subtitle_text("Hello there.\nERNEST: Fine.") == \
            "Hello there.\nERNEST: Fine."
        assert format_subtitle_text("He left.\n[ door slams ]") == \
            "He left.\n[ door slams ]"
        assert format_subtitle_text("- [ <i>Morse code</i> ]") == "- [ <i>Morse code</i> ]"

    def test_format_width_counts_spaces(self):
        out = format_subtitle_text("What are you doing? Did you bring my dinner?")
        lines = out.split("\n")
        assert len(lines) == 2
        assert all(len(re.sub(r"<[^>]+>", "", ln)) <= 42 for ln in lines)

    def test_format_italics_and_balance_across_wrap(self):
        out = format_subtitle_text(
            "<i>This is a long italic sentence that needs to be split across two lines.</i>"
        )
        lines = out.split("\n")
        assert len(lines) == 2
        assert all(len(re.sub(r"<[^>]+>", "", ln)) <= 42 for ln in lines)
        assert "<i>" in lines[0] and lines[0].endswith("</i>")
        assert lines[1].startswith("<i>") and lines[1].endswith("</i>")
        assert validate_subtitle_text(out) == []

    def test_format_name_and_italic_line_breaks(self):
        out = format_subtitle_text("And also see\n<i>Hiccup</i> now.")
        assert out == "And also see <i>Hiccup</i> now."

        out = format_subtitle_text("Lembras-te de como funciona,\n<i>ranger</i> Pentecost.")
        assert "funciona, <i>ranger</i> Pentecost." in out

    def test_validate_issues(self):
        assert validate_subtitle_text("Hello <i>world</i>.") == []
        assert "empty" in validate_subtitle_text("")
        assert "empty" in validate_subtitle_text("<i></i>")
        assert "replacement_char" in validate_subtitle_text("bad \ufffd char")
        assert "control_char" in validate_subtitle_text("bad\x07char")
        assert "residual_wrapper" in validate_subtitle_text("<think>x</think>hi")
        assert "residual_wrapper" in validate_subtitle_text("**bold**")
        assert "residual_wrapper" in validate_subtitle_text("\\(x\\)")
        assert "residual_wrapper" in validate_subtitle_text("<|Text|> hi")
        assert "residual_wrapper" in validate_subtitle_text("```\nhi\n```")
        assert "residual_wrapper" in validate_subtitle_text("<h1>hi</h1>")
        assert "residual_wrapper" in validate_subtitle_text("---\nprimary_language: en\n---\nhi")
        assert "cjk_text" in validate_subtitle_text("图片中的文本内容是：hi")
        assert "greek_wrong_script" in validate_subtitle_text("'Oxı!", lang="el")
        assert "greek_wrong_script" in validate_subtitle_text("Eγώ-")
        assert validate_subtitle_text("Έρχονται. Δύο λεπτά ακόμα!", lang="ell") == []
        assert "unbalanced_italics" in validate_subtitle_text("<i>hello")
        assert "overlong" in validate_subtitle_text("x" * 10 + "\n" + "y" * 85)
        assert validate_subtitle_text("A" * 42 + "\n" + "B" * 42) == []

    def test_clean_cue(self):
        r = clean_cue("qwen3vl_8b", "Hello there.", lang="eng")
        assert r.ok and r.text == "Hello there."

        r = clean_cue("olmocr2_7b", "---\nis_table: False\n---", lang="no")
        assert not r.ok and r.needs_retry and "empty" in r.issues

        r = clean_cue("dots_ocr", "- [ *Morse code* ]\n\n- Hmm!", lang="en")
        assert r.ok
        assert r.text == "- [ <i>Morse code</i> ]\n- Hmm!"

        r = clean_cue("mineru25_pro", "'Oxı!", lang="el")
        assert "greek_wrong_script" in r.issues

        r = clean_cue("qwen3vl_8b", "alpha beta " * 20, lang="en")
        assert not r.ok and r.needs_retry and "overlong" in r.issues

    def test_saved_raw_regression(self):
        """Decoders leave no known wrapper markers across all saved model outputs."""
        supported = {"dots_ocr", "mineru25_pro", "olmocr2_7b", "qwen3vl_8b",
                     "lightonocr3_0.8b", "lightonocr3_4b"}
        allowed = {
            "dots_ocr": {"empty", "greek_wrong_script"},
            "mineru25_pro": {"replacement_char", "cjk_text", "greek_wrong_script"},
            "olmocr2_7b": {"empty", "greek_wrong_script"},
            "qwen3vl_8b": {"greek_wrong_script", "residual_wrapper"},
            "lightonocr3_0.8b": {"greek_wrong_script", "residual_wrapper"},
            "lightonocr3_4b": {"greek_wrong_script", "residual_wrapper"},
        }
        saved = list(_iter_saved_raw())
        if not saved:
            self.skipTest("saved raw model outputs are not present in this checkout")
        checked = 0
        for name, kind, data in saved:
            if name not in supported:
                continue
            rows = []
            if isinstance(data, list):
                rows = [(r.get("raw"), r.get("lang")) for r in data]
            else:
                for recs in data.values():
                    rows.extend((r.get("raw"), None) for r in recs)
            for raw, lang in rows:
                checked += 1
                res = clean_cue(name, raw, lang=lang if lang in ("el", "ell") else None)
                extra = set(res.issues) - allowed[name] - {"overlong"}
                assert not extra, (
                    f"{name}/{kind} raw={raw!r} -> {res.text!r} issues={res.issues}"
                )
                if name == "dots_ocr":
                    assert "*" not in res.text, repr(res.text)
                if name == "olmocr2_7b":
                    assert "primary_language:" not in res.text, repr(res.text)
                if name.startswith("lighton"):
                    assert "<think" not in res.text.lower() and "```" not in res.text, repr(res.text)
                if name == "mineru25_pro":
                    assert chr(92) + "(" not in res.text and chr(92) + "[" not in res.text, repr(res.text)
        assert checked > 0


def _iter_saved_raw():
    for path in sorted(glob.glob(os.path.join(ROOT, "work/gold_tos/results/*.json"))):
        with open(path, encoding="utf-8") as f:
            yield os.path.basename(path)[:-5], "gold", json.load(f)
    for path in sorted(glob.glob(os.path.join(ROOT, "work/dev/results/*.json"))):
        with open(path, encoding="utf-8") as f:
            yield os.path.basename(path)[:-5], "dev", json.load(f)


if __name__ == "__main__":
    unittest.main()
