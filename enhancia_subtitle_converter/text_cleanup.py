#!/usr/bin/env python3
"""Reliable post-OCR cleanup for subtitle text.

Pipeline stages:
1. sanitize_transport(raw): model-agnostic transport cleanup.
2. decode_model_output(model, text): strict per-model output adapter.
3. format_subtitle_text(text): semantic line breaks and balanced wrapping.
4. validate_subtitle_text(text, lang=None): blocking issues for retry/fallback.

`clean_cue` chains the four stages and returns a `CleanedCue`.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

TAG_RE = re.compile(r"<[^>]+>")
ITALIC_OPEN_RE = re.compile(r"<i\s*>", re.I)
ITALIC_CLOSE_RE = re.compile(r"</i\s*>", re.I)
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")

# Invisible/format characters that should never reach subtitle text.
_INVISIBLE = {
    "\ufeff", "\u200b", "\u200c", "\u200d", "\u2060", "\u200e", "\u200f",
    "\u202a", "\u202b", "\u202c", "\u202d", "\u202e", "\u2066", "\u2067",
    "\u2068", "\u2069", "\u00ad",
}


# ---------------------------------------------------------------------------
# Stage 1: transport sanitization (model-agnostic)
# ---------------------------------------------------------------------------

def sanitize_transport(raw: str | None) -> str:
    """Clean transport-level noise without interpreting model wrappers."""
    if not raw:
        return ""
    t = raw.replace("\r\n", "\n").replace("\r", "\n")
    t = unicodedata.normalize("NFC", t)
    t = "".join(ch for ch in t if ch not in _INVISIBLE)
    # Remove control chars except newline; turn tabs/horizontal spaces into spaces.
    cleaned = []
    for ch in t:
        if ch == "\n":
            cleaned.append(ch)
        elif ch == "\t":
            cleaned.append(" ")
        elif unicodedata.category(ch) == "Cc":
            continue
        elif ch in ("\u00a0", "\u202f", "\u2009", "\u200a"):
            cleaned.append(" ")
        else:
            cleaned.append(ch)
    t = "".join(cleaned)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in t.split("\n")]
    t = "\n".join(lines)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


# ---------------------------------------------------------------------------
# Stage 2: strict per-model output adapters
# ---------------------------------------------------------------------------

MODEL_ALIASES = {
    # Qwen3-VL-8B
    "qwen": "qwen3vl_8b",
    "qwen3vl_8b": "qwen3vl_8b",
    "qwen3_vl_8b": "qwen3vl_8b",
    "qwen3vl8b": "qwen3vl_8b",
    "qwen3_vl_8b_instruct": "qwen3vl_8b",
    # dots.ocr
    "dots": "dots_ocr",
    "dots_ocr": "dots_ocr",
    "dotsocr": "dots_ocr",
    # MinerU2.5-Pro
    "mineru": "mineru25_pro",
    "mineru25_pro": "mineru25_pro",
    "mineru2_5_pro": "mineru25_pro",
    "mineru2_5": "mineru25_pro",
    # olmOCR-2-7B
    "olmocr": "olmocr2_7b",
    "olmocr2": "olmocr2_7b",
    "olmocr2_7b": "olmocr2_7b",
    "olmocr_2_7b": "olmocr2_7b",
    # LightOnOCR-3
    "lighton": "lightonocr3_0_8b",
    "lightonocr3_0_8b": "lightonocr3_0_8b",
    "lightonocr3_1b": "lightonocr3_1b",
    "lightonocr3_4b": "lightonocr3_4b",
}


def normalize_model_name(model: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(model).strip().lower()).strip("_")
    if s in MODEL_ALIASES:
        return MODEL_ALIASES[s]
    if re.fullmatch(r"qwen3_vl_8b(?:_instruct)?(?:_q8(?:_0)?)?", s):
        return "qwen3vl_8b"
    if re.fullmatch(r"lightonocr3_(?:0_8b|1b|4b)", s):
        return s
    if re.fullmatch(r"lightonocr_3_(?:0_8b|1b|4b)", s):
        return s.replace("lightonocr_3_", "lightonocr3_")
    raise ValueError(f"unsupported OCR model for cleanup: {model!r}")


def _unwrap_code_fences(t: str) -> str:
    t = re.sub(r"\A\s*```[^\n]*\n(.*?)\n?```\s*\Z", r"\1", t, flags=re.S)
    t = re.sub(r"(?m)^\s*```[^\n]*\s*$", "", t)
    return t


def _decode_dots(text: str) -> str:
    t = _unwrap_code_fences(text)
    # Markdown headings are layout artifacts on subtitle cues.
    t = re.sub(r"(?m)^\s*#{1,6}\s*", "", t)
    # Leading "* " bullets are artifacts; preserve "- " which is a dialogue dash.
    t = re.sub(r"(?m)^(\s*)\*\s+", r"\1", t)
    # Bold is not representable/needed in SRT; unwrap it.
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t, flags=re.S)
    # Single-star emphasis maps to SRT italics.
    t = re.sub(r"\*([^*]+?)\*", r"<i>\1</i>", t, flags=re.S)
    # Unmatched star markers left by split layout blocks.
    t = t.replace("*", "")
    t = re.sub(r"<i>\s+", "<i>", t)
    t = re.sub(r"\s+</i>", "</i>", t)
    return t


def _decode_mineru(text: str) -> str:
    # Only unwrap the LaTeX delimiter forms MinerU emits around emphasized text.
    t = text.replace("\\(", "").replace("\\)", "")
    t = t.replace("\\[", "").replace("\\]", "")
    return t


def _decode_olmocr(text: str) -> str:
    if re.match(r"\A---[ \t]*\n", text):
        m = re.match(r"\A---[ \t]*\n.*?\n---[ \t]*(?:\n|\Z)", text, flags=re.S)
        if m:
            body = text[m.end():].strip()
            # Strict: if front matter is the entire output, yield empty text so
            # validation marks the cue as needing retry/fallback.
            return body
    return text


def _decode_lighton(text: str) -> str:
    t = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", text, flags=re.S | re.I)
    t = _unwrap_code_fences(t)
    return t


def decode_model_output(model: str, text: str) -> str:
    """Apply the strict adapter for `model`; reject unknown models."""
    canonical = normalize_model_name(model)
    t = sanitize_transport(text)
    if canonical == "qwen3vl_8b":
        return t
    if canonical == "dots_ocr":
        return sanitize_transport(_decode_dots(t))
    if canonical == "mineru25_pro":
        return sanitize_transport(_decode_mineru(t))
    if canonical == "olmocr2_7b":
        return sanitize_transport(_decode_olmocr(t))
    if canonical.startswith("lightonocr3_"):
        return sanitize_transport(_decode_lighton(t))
    raise ValueError(f"unsupported OCR model for cleanup: {model!r}")


# ---------------------------------------------------------------------------
# Stage 3: subtitle layout formatting
# ---------------------------------------------------------------------------

DIALOGUE_RE = re.compile(r"^((?:<i>\s*)*)\s*[-\u2013\u2014]\s*", re.I)
NAME_RE = re.compile(
    r"^(?:<i>\s*)?(?:[A-Z\u0391-\u03a9][A-Z0-9\u0391-\u03a9 .'’\-]{0,24}"
    r"|[A-Z\u0391-\u03a9][a-z\u03b1-\u03c9]{1,15}):(?:\s|$)"
)


def _visible(s: str) -> str:
    return TAG_RE.sub("", s)


def _italic_delta(s: str) -> int:
    return len(ITALIC_OPEN_RE.findall(s)) - len(ITALIC_CLOSE_RE.findall(s))


def _starts_whole_line_italic(line: str, italic_open: int) -> bool:
    if italic_open > 0:
        return False
    s = line.lstrip()
    m = re.match(r"^<i\s*>", s, re.I)
    if not m:
        return False
    rest = s[m.end():]
    close = re.search(r"</i\s*>", rest, re.I)
    if close is None:
        return True
    after = TAG_RE.sub("", rest[close.end():]).strip()
    return not after


def _is_semantic_start(line: str, italic_open: int) -> bool:
    visible = _visible(line).strip()
    if not visible:
        return False
    if re.match(r"^[-\u2013\u2014]", visible):
        return True
    if NAME_RE.match(line):
        return True
    if visible[0] in "[(":
        return True
    if _starts_whole_line_italic(line, italic_open):
        return True
    return False


def _join_logical_lines(text: str) -> list[str]:
    logical: list[str] = []
    cur = ""
    italic_open = 0
    prev_blank = False
    prev_standalone_italic = False

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            prev_blank = True
            continue
        starts_italic = bool(re.match(r"^\s*<i\s*>", line, re.I))
        sem = _is_semantic_start(line, italic_open)
        if prev_blank and cur:
            sem = True
        if prev_standalone_italic and not starts_italic and italic_open == 0:
            sem = True
        if not cur:
            cur = line
        elif sem:
            logical.append(cur)
            cur = line
        else:
            cur = cur.rstrip() + " " + line.lstrip()

        italic_open = max(0, italic_open + _italic_delta(line))
        prev_standalone_italic = bool(
            re.match(r"^\s*<i\b.*</i\s*>\s*$", line, re.I)
        ) and italic_open == 0
        prev_blank = False
    if cur:
        logical.append(cur)
    return logical


def _normalize_logical_line(line: str) -> str:
    line = line.replace("\u2026", "...")
    line = re.sub(r"\s+", " ", line).strip()
    line = re.sub(r"<i\s*>\s+", "<i>", line, flags=re.I)
    line = re.sub(r"\s+</i\s*>", "</i>", line, flags=re.I)
    line = DIALOGUE_RE.sub(lambda m: m.group(1) + "- ", line)
    return line.strip()


def _split_tokens(line: str) -> list[str]:
    raw_tokens = [t for t in line.split(" ") if t]
    tokens: list[str] = []
    pending = ""
    for tok in raw_tokens:
        if not _visible(tok):
            if tokens:
                tokens[-1] = tokens[-1] + " " + tok
            else:
                pending += tok
        else:
            tokens.append((pending + tok).strip())
            pending = ""
    if pending and tokens:
        tokens[-1] += " " + pending.strip()
    return tokens


def _wrap_line(line: str, max_width: int, max_lines: int) -> list[str]:
    tokens = _split_tokens(line)
    if not tokens:
        return [line]
    widths = [len(_visible(t)) for t in tokens]
    total = sum(widths) + max(0, len(widths) - 1)
    if max_width <= 0 or total <= max_width or max_lines <= 1 or len(tokens) < 2:
        return [line]

    k = min(max_lines, max(2, math.ceil(total / max_width)), len(tokens))
    if k <= 1:
        return [line]

    cum = [0]
    for t in tokens:
        cum.append(cum[-1] + _italic_delta(t))
    pref = [0]
    for w in widths:
        pref.append(pref[-1] + w)

    @lru_cache(maxsize=None)
    def solve(groups: int, start: int):
        if groups == 1:
            w = pref[len(tokens)] - pref[start] + max(0, len(tokens) - start - 1)
            return (w, w * w, (len(tokens),))
        best = None
        for end in range(start + 1, len(tokens) - groups + 2):
            w = pref[end] - pref[start] + max(0, end - start - 1)
            sub = solve(groups - 1, end)
            if sub is None:
                continue
            cand = (max(w, sub[0]), w * w + sub[1], (end,) + sub[2])
            if best is None or cand[:2] < best[:2]:
                best = cand
        return best

    plan = solve(k, 0)
    if plan is None:
        return [line]
    cuts = plan[2]
    out: list[str] = []
    start = 0
    for end in cuts:
        part = " ".join(tokens[start:end])
        before, after = cum[start], cum[end]
        if before > 0:
            part = ("<i>" * before) + part
        if after > 0:
            part = part + ("</i>" * after)
        out.append(re.sub(r"\s+", " ", part).strip())
        start = end
    return out


def format_subtitle_text(text: str, *, max_width: int = 42, max_lines: int = 2) -> str:
    """Join soft wraps, keep semantic line breaks, and wrap to <= max_width."""
    t = sanitize_transport(text)
    logical = _join_logical_lines(t)
    if not logical:
        return ""
    normalized = [_normalize_logical_line(ln) for ln in logical]
    if len(normalized) >= max_lines:
        # Preserve deterministic semantic lines (dialogue/name/brackets/italic).
        return "\n".join(normalized)
    out: list[str] = []
    for ln in normalized:
        out.extend(_wrap_line(ln, max_width, max_lines))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Stage 4: validation for retry/fallback decisions
# ---------------------------------------------------------------------------

_ALLOWED_TAGS = {"<i>", "</i>"}
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
LINKS_RE = re.compile(r"\[[^\]]+\]\([^)]+\)")


def _is_greek_lang(lang: str | None) -> bool:
    if not lang:
        return False
    return str(lang).strip().lower() in {"el", "ell", "gre", "greek"}


def _script(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return None
    if name.startswith("LATIN"):
        return "latin"
    if name.startswith("GREEK"):
        return "greek"
    return None


def validate_subtitle_text(text: str, *, lang: str | None = None) -> list[str]:
    """Return blocking validation issue codes (empty list means valid)."""
    issues: list[str] = []
    t = text or ""

    visible = _visible(t)
    if not visible.strip():
        issues.append("empty")
    if any(len(line) > 60 for line in visible.split("\n")) or len(visible) > 90:
        issues.append("overlong")
    if "\ufffd" in t:
        issues.append("replacement_char")
    if any(unicodedata.category(c) == "Cc" and c != "\n" for c in t):
        issues.append("control_char")

    residual = False
    if re.search(r"<\s*/?\s*think\b", t, re.I):
        residual = True
    if "<|" in t or "```" in t:
        residual = True
    if re.search(r"\\[()\[\]]|\\[A-Za-z]+\s*\{", t):
        residual = True
    if LINKS_RE.search(t):
        residual = True
    if "*" in t:
        residual = True
    if re.search(r"(?m)^\s*#{1,6}\s", t):
        residual = True
    if re.search(r"(?m)^\s*---(?:\s|$)", t) or "primary_language:" in t:
        residual = True
    for tag in _HTML_TAG_RE.findall(t):
        if re.sub(r"\s+", "", tag).lower() not in _ALLOWED_TAGS:
            residual = True
            break
    if residual:
        issues.append("residual_wrapper")

    if CJK_RE.search(t):
        issues.append("cjk_text")

    latin = any(_script(c) == "latin" for c in t)
    greek = any(_script(c) == "greek" for c in t)
    mixed_token = False
    if greek and latin:
        for tok in re.split(r"\s+", t):
            scripts = {_script(c) for c in tok if _script(c)}
            if "latin" in scripts and "greek" in scripts:
                mixed_token = True
                break
    if (_is_greek_lang(lang) and latin) or mixed_token:
        issues.append("greek_wrong_script")

    if len(ITALIC_OPEN_RE.findall(t)) != len(ITALIC_CLOSE_RE.findall(t)):
        issues.append("unbalanced_italics")

    return issues


# ---------------------------------------------------------------------------
# End-to-end helper
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CleanedCue:
    text: str
    issues: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def needs_retry(self) -> bool:
        return bool(self.issues)


def clean_cue(
    model: str,
    raw: str | None,
    *,
    lang: str | None = None,
    max_width: int = 42,
    max_lines: int = 2,
) -> CleanedCue:
    text = sanitize_transport(raw)
    text = decode_model_output(model, text)
    text = format_subtitle_text(text, max_width=max_width, max_lines=max_lines)
    issues = validate_subtitle_text(text, lang=lang)
    return CleanedCue(text=text, issues=tuple(issues))


__all__ = [
    "CleanedCue",
    "clean_cue",
    "decode_model_output",
    "format_subtitle_text",
    "normalize_model_name",
    "sanitize_transport",
    "validate_subtitle_text",
]
