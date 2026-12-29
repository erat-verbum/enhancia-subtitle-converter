"""Post-OCR verification: consensus flags, offline anomaly flags and bitmap checks.

The verification pass runs after the primary OCR and word/italic cleanup. It:

1. Compares punctuation and word casing across Qwen, RapidOCR and nOCR, producing
   review candidates instead of blindly rewriting on votes.
2. Adds cheap offline anomaly flags (lowercase after sentence punctuation,
   inconsistent all-caps caption casing, unknown lowercase words from a bundled
   offline dictionary) that only flag cues.
3. Verifies flagged punctuation against the source bitmap glyphs and, for
   unresolved word/case flags, asks the OCR model for a focused re-read. Only
   high-confidence changes are applied; anything ambiguous stays flagged.
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Callable, Sequence

from .text_cleanup import validate_subtitle_text

TAG_RE = re.compile(r"<[^>]+>")
TOKEN_RE = re.compile(r"[\w\u00c0-\u024f]+(?:['’\-][\w\u00c0-\u024f]+)*")
CAPTION_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]")
SENTENCE_LOWER_RE = re.compile(r"([.!?])(\s+)([a-z])")
INITIALISM_RE = re.compile(r"(?:^|[\s\"'(\[])(?:[A-Za-z]\.){2,}$")

REVIEW_PROMPT = (
    "Transcribe the subtitle text in this image exactly as written. "
    "Reply with the transcription only, no commentary. Preserve line breaks. "
    "Use <i>...</i> for italicized text. Pay special attention to spelling, "
    "capitalization and punctuation, especially commas versus periods. "
    "The language is {language}."
)

_SIMPLE_CASE_PATTERNS = {"upper", "lower", "title"}
_BITMAP_PUNCT_CODES = {"consensus_punct", "lowercase_after_punct"}


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _visible(text: str) -> str:
    return TAG_RE.sub("", text or "")


def _word_spans(text: str) -> list[tuple[int, int, str]]:
    masked = TAG_RE.sub(lambda m: " " * len(m.group(0)), text or "")
    return [(m.start(), m.end(), m.group(0)) for m in TOKEN_RE.finditer(masked)]


def _join_engine_lines(lines) -> str | None:
    if lines is None:
        return None
    if isinstance(lines, str):
        return lines
    if isinstance(lines, Sequence):
        return "\n".join(str(x) for x in lines)
    return None


def _punctuation_sequence(text: str, chars: str) -> str:
    visible = _visible(text).replace("…", "...")
    return "".join(ch for ch in visible if ch in chars)


def _case_pattern(token: str) -> str | None:
    letters = [ch for ch in token if ch.isalpha()]
    if not letters:
        return None
    if all(ch.isupper() for ch in letters):
        return "upper"
    if all(ch.islower() for ch in letters):
        return "lower"
    if letters[0].isupper() and all(ch.islower() for ch in letters[1:]):
        return "title"
    return "mixed"


def _shape_word(token: str, pattern: str) -> str:
    if pattern == "upper":
        return token.upper()
    if pattern == "lower":
        return token.lower()
    if pattern == "title":
        out = []
        first_letter = True
        for ch in token:
            if ch.isalpha():
                out.append(ch.upper() if first_letter else ch.lower())
                first_letter = False
            else:
                out.append(ch)
        return "".join(out)
    return token


def _similar_words(a: str, b: str) -> bool:
    af, bf = a.casefold(), b.casefold()
    if af == bf:
        return True
    if abs(len(af) - len(bf)) > 1:
        return False
    return (
        difflib.SequenceMatcher(None, af, bf, autojunk=False).ratio() >= 0.7
    )


def _align_tokens(primary: list[str], other: list[str]) -> dict[int, str]:
    if len(primary) == len(other):
        return dict(enumerate(other))
    matcher = difflib.SequenceMatcher(
        None,
        [t.casefold() for t in primary],
        [t.casefold() for t in other],
        autojunk=False,
    )
    pairs: dict[int, str] = {}
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            continue
        for offset in range(i2 - i1):
            pairs[i1 + offset] = other[j1 + offset]
    return pairs


# ---------------------------------------------------------------------------
# Step 1: structured punctuation/case consensus (flags only)
# ---------------------------------------------------------------------------

def structured_consensus_flags(
    text: str,
    rapid_lines,
    nocr_lines,
    lang: str = "en",
) -> list[dict]:
    flags: list[dict] = []
    engines: list[tuple[str, str]] = []
    for name, lines in (("rapid", rapid_lines), ("nocr", nocr_lines)):
        joined = _join_engine_lines(lines)
        if joined and _visible(joined).strip():
            engines.append((name, joined))
    if not engines:
        return flags

    for chars, code in ((".,", "consensus_punct"), ("!?;:", "consensus_other_punct")):
        primary = _punctuation_sequence(text, chars)
        diffs = {}
        for name, joined in engines:
            seq = _punctuation_sequence(joined, chars)
            if seq != primary:
                diffs[name] = seq
        if diffs:
            detail = f"primary={primary!r} " + " ".join(
                f"{name}={seq!r}" for name, seq in sorted(diffs.items())
            )
            flag = {
                "code": code,
                "detail": detail,
                "resolved": False,
                "resolution": "",
            }
            if code == "consensus_punct":
                flag["candidates"] = sorted(set(diffs.values()))
            flags.append(flag)

    primary_spans = _word_spans(text)
    primary_tokens = [tok for _, _, tok in primary_spans]
    engine_pairs: dict[str, dict[int, str]] = {}
    for name, joined in engines:
        other_tokens = [tok for _, _, tok in _word_spans(joined)]
        engine_pairs[name] = _align_tokens(primary_tokens, other_tokens)

    for index, token in enumerate(primary_tokens):
        primary_pattern = _case_pattern(token)
        votes: dict[str, str] = {}
        for name, pairs in engine_pairs.items():
            candidate = pairs.get(index)
            if not candidate or not _similar_words(token, candidate):
                continue
            pattern = _case_pattern(candidate)
            if pattern in _SIMPLE_CASE_PATTERNS:
                votes[name] = pattern
        if not votes or not any(p != primary_pattern for p in votes.values()):
            continue
        patterns = set(votes.values())
        suggested = None
        if len(patterns) == 1:
            only = next(iter(patterns))
            if only != primary_pattern:
                suggested = only
        flags.append(
            {
                "code": "case_disagreement",
                "detail": f"primary={token!r} "
                + " ".join(f"{k}={v!r}" for k, v in sorted(votes.items())),
                "token_index": index,
                "suggested": suggested,
                "resolved": False,
                "resolution": "",
            }
        )
    return flags


# ---------------------------------------------------------------------------
# Step 2: offline anomaly checks (flags only)
# ---------------------------------------------------------------------------

def load_offline_lexicon(path: str | Path | None) -> frozenset[str] | None:
    if not path:
        return None
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            words = {
                line.split()[0].casefold()
                for line in fh
                if line.strip() and not line.lstrip().startswith("#")
            }
    except OSError:
        return None
    return frozenset(words) if words else None


def _is_initialism(prefix: str) -> bool:
    return bool(INITIALISM_RE.search(prefix))


def _lowercase_after_punctuation(text: str) -> list[dict]:
    visible = _visible(text)
    flags = []
    for match in SENTENCE_LOWER_RE.finditer(visible):
        punct = match.group(1)
        index = match.start(1)
        if punct == ".":
            if index > 0 and visible[index - 1] == ".":
                continue
            prefix = visible[: index + 1]
            if _is_initialism(prefix):
                continue
        snippet = visible[max(0, match.start() - 18) : min(len(visible), match.end() + 12)]
        flags.append(
            {
                "code": "lowercase_after_punct",
                "detail": snippet.replace("\n", " ").strip(),
                "resolved": False,
                "resolution": "",
            }
        )
    return flags


def _caption_case_flags(text: str) -> list[dict]:
    flags = []
    for caption in CAPTION_RE.findall(_visible(text)):
        for match in TOKEN_RE.finditer(caption):
            token = match.group(0)
            if _case_pattern(token) != "mixed":
                continue
            letters = [ch for ch in token if ch.isalpha()]
            upper = sum(1 for ch in letters if ch.isupper())
            lower = len(letters) - upper
            if upper > lower:
                flags.append(
                    {
                        "code": "mixed_case_caption",
                        "detail": f"caption={caption!r} token={token!r}",
                        "resolved": False,
                        "resolution": "",
                    }
                )
    return flags


def _unknown_word_flags(
    text: str, lexicon: frozenset[str] | None, lang: str | None
) -> list[dict]:
    if not lexicon:
        return []
    if (lang or "").strip().lower() not in {"", "en", "eng", "english"}:
        return []
    flags = []
    for index, (_start, _end, token) in enumerate(_word_spans(text)):
        if len(token) < 3 or not token.isalpha():
            continue
        # Names, acronyms and sentence-initial capitals are too noisy to flag here.
        if token[0].isupper():
            continue
        if token.casefold() in lexicon:
            continue
        flags.append(
            {
                "code": "unknown_word",
                "detail": f"token={token!r}",
                "token_index": index,
                "resolved": False,
                "resolution": "",
            }
        )
    return flags


def offline_anomaly_flags(
    text: str,
    *,
    lexicon: frozenset[str] | None = None,
    lang: str | None = "en",
) -> list[dict]:
    flags = _lowercase_after_punctuation(text)
    flags.extend(_caption_case_flags(text))
    flags.extend(_unknown_word_flags(text, lexicon, lang))
    return flags


# ---------------------------------------------------------------------------
# Step 3: source-bitmap verification
# ---------------------------------------------------------------------------

def _line_bands(ink) -> list[tuple[int, int]]:
    import numpy as np

    ys = np.where(ink.any(axis=1))[0]
    if len(ys) == 0:
        return []
    bands = []
    start = prev = int(ys[0])
    for raw_y in ys[1:]:
        y = int(raw_y)
        if y - prev > 8:
            bands.append((start, prev + 1))
            start = y
        prev = y
    bands.append((start, prev + 1))
    return bands


def detect_bitmap_punctuation(png: bytes | None) -> str | None:
    """Return the ordered ``.``/``,`` glyph sequence found in a cue bitmap.

    The check is geometric, not language-based: period dots sit on the text
    baseline with no descender; commas carry ink below the baseline (attached
    or detached in the bitmap font). Dots belonging to ``! ? : ;`` and similar
    punctuation are excluded by inspecting the glyph components around them.
    Returns ``None`` when image dependencies/decoding are unavailable.
    """
    if not png:
        return None
    try:
        import cv2
        import numpy as np
    except Exception:
        return None
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # Normalize native-size wide cues to the 2x scale used by _bitmap_to_png.
    ink = (img < 128).astype(np.uint8)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, 8)
    heights = [
        int(stats[i][3]) for i in range(1, count) if int(stats[i][4]) >= 6
    ]
    if heights and max(heights) < 26:
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        ink = (img < 128).astype(np.uint8)
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, 8)

    comps = []
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        comps.append((x, y, w, h, area))
    if not comps:
        return ""

    from collections import Counter

    max_h = max(c[3] for c in comps)
    big_global = [c for c in comps if c[3] >= max_h * 0.55]
    line_gap = max(1.0, max_h * 0.08)
    line_ranges: list[list[int]] = []
    if big_global:
        for c in sorted(big_global, key=lambda c: c[1]):
            top = c[1]
            bottom = top + c[3]
            if not line_ranges or top > line_ranges[-1][1] + line_gap:
                line_ranges.append([top, bottom])
            else:
                line_ranges[-1][1] = max(line_ranges[-1][1], bottom)
        line_top = line_ranges[0][0]
    else:
        line_ranges = [[min(c[1] for c in comps), max(c[1] + c[3] for c in comps)]]
        line_top = line_ranges[0][0]

    boundaries = [
        (line_ranges[i][1] + line_ranges[i + 1][0]) / 2.0
        for i in range(len(line_ranges) - 1)
    ]
    bands: list[list[tuple[int, int, int, int, int]]] = [
        [] for _ in line_ranges
    ]
    for c in comps:
        center = c[1] + c[3] / 2.0
        li = 0
        while li < len(boundaries) and center > boundaries[li]:
            li += 1
        bands[li].append(c)

    result: list[tuple[str, int, int, int, int, float]] = []
    for li, band in enumerate(bands):
        if not band:
            continue
        max_h_band = max(c[3] for c in band)
        big = [c for c in band if c[3] >= max_h_band * 0.45]
        if not big:
            continue
        glyph_h = float(np.median([c[3] for c in big]))
        max_bottom = max(c[1] + c[3] for c in band)
        bottom_cutoff = max_bottom - max_h_band * 0.45
        baseline_votes = []
        for bx, by, bw, bh, _ba in band:
            bottom = by + bh
            if bottom < bottom_cutoff:
                continue
            if bh >= max_h_band * 0.45 or bw <= bh * 1.8:
                baseline_votes.append(bottom)
        bottoms = Counter(baseline_votes)
        max_count = max(bottoms.values())
        baseline = min(
            bottom for bottom, count in bottoms.items() if count == max_count
        )
        max_dot_w = max(2.0, glyph_h * 0.36)
        top_min = baseline - glyph_h * 0.34
        top_max = baseline - max(1.0, glyph_h * 0.04)
        left_reach = max(1.0, glyph_h * 0.09)

        line_candidates: list[tuple[str, int, int, int, int, float]] = []
        for x, y, w, h, _area in sorted(band, key=lambda c: c[0]):
            if w > max_dot_w or h > glyph_h * 0.65:
                continue
            if not (top_min <= y <= top_max):
                continue

            # Periods in an ellipsis run (e.g. "dalykai...") must not be
            # discarded just because an i-dot or apostrophe sits above one dot.
            dot_run = False
            for ox, oy, ow, oh, _oa in band:
                if (ox, oy, ow, oh, _oa) == (x, y, w, h, _area):
                    continue
                if abs(oy - y) > 1 or oh > glyph_h * 0.3 or ow > max_dot_w:
                    continue
                gap = ox - (x + w)
                if 0 <= gap <= glyph_h * 0.8:
                    dot_run = True
                    break

            # Exclude dots belonging to ! ? : ; if another component hangs
            # directly above with a gap (colon dot, exclamation stem, ? hook).
            above_part = False
            cx = x + w / 2.0
            for ox, oy, ow, oh, _oa in band:
                if (ox, oy, ow, oh, _oa) == (x, y, w, h, _area):
                    continue
                if oy + oh > y:
                    continue
                gap = y - (oy + oh)
                if gap < 0 or gap > glyph_h * 0.9:
                    continue
                dx = abs(cx - (ox + ow / 2.0))
                dot_like = (
                    not dot_run
                    and ow <= max_dot_w
                    and ow <= oh * 1.8
                    and oh <= glyph_h * 0.3
                    and gap <= glyph_h * 0.9
                    and dx <= glyph_h * 0.35
                )
                if dot_like:
                    # i/j dots sit above their letter stem; colon/semicolon
                    # upper dots do not. Do not let an i/j dot hide a nearby
                    # period or comma.
                    ocx = ox + ow / 2.0
                    for sx, sy, sw, sh, _sa in band:
                        if (sx, sy, sw, sh, _sa) in (
                            (x, y, w, h, _area),
                            (ox, oy, ow, oh, _oa),
                        ):
                            continue
                        if sy < oy + oh - max(1.0, glyph_h * 0.05):
                            continue
                        if sy + sh < y:
                            continue
                        if sh < glyph_h * 0.45:
                            continue
                        if abs((sx + sw / 2.0) - ocx) > glyph_h * 0.3:
                            continue
                        dot_like = False
                        break
                tall_part = (
                    ow <= glyph_h * 1.25
                    and oh >= glyph_h * 0.5
                    and gap <= glyph_h * 0.4
                    and dx <= glyph_h * 0.42
                )
                if dot_like or tall_part:
                    above_part = True
                    break
            if not above_part:
                # Also catch question/exclamation hooks merged with a neighbor
                # glyph: look for ink directly above the dot in its columns.
                near_top = max(line_ranges[li][0] - 1, y - int(glyph_h * 0.35))
                if near_top < y and ink[near_top:y, x : x + w].any():
                    above_part = True
            if above_part:
                continue

            if y + h > baseline:
                tail = True
            else:
                tail = False
                for tx, ty, tw, th, _ta in band:
                    if (tx, ty, tw, th, _ta) == (x, y, w, h, _area):
                        continue
                    if ty < baseline - max(1.0, glyph_h * 0.04):
                        continue
                    if ty > baseline + glyph_h * 0.55:
                        continue
                    if th > glyph_h * 0.55 or tw > max_dot_w * 1.6:
                        continue
                    if tx > x + w + left_reach or tx + tw < x - left_reach:
                        continue
                    tail = True
                    break
            line_candidates.append(
                ("," if tail else ".", x, y, w, h, glyph_h)
            )

        # Low opening double quotes ("„") are two adjacent comma-shaped marks.
        skip = set()
        for i in range(len(line_candidates) - 1):
            if i in skip or i + 1 in skip:
                continue
            c1, c2 = line_candidates[i], line_candidates[i + 1]
            if c1[0] != "," or c2[0] != ",":
                continue
            _, x1, y1, w1, h1, gh1 = c1
            _, x2, y2, w2, h2, _gh2 = c2
            gap = x2 - (x1 + w1)
            if (
                abs(y1 - y2) <= max(1.0, gh1 * 0.1)
                and abs(w1 - w2) <= max(1.0, gh1 * 0.15)
                and abs(h1 - h2) <= max(1.0, gh1 * 0.15)
                and 0 <= gap <= gh1 * 0.35
            ):
                skip.update((i, i + 1))
        for i, item in enumerate(line_candidates):
            if i not in skip:
                result.append(item)
    return "".join(item[0] for item in result)


def _replace_punctuation_chars(text: str, detected: str) -> str | None:
    positions = [i for i, ch in enumerate(text) if ch in ".,"]
    if len(positions) != len(detected):
        return None
    chars = list(text)
    for pos, ch in zip(positions, detected):
        chars[pos] = ch
    return "".join(chars)


def _apply_span_edits(
    text: str, edits: list[tuple[int, int, str]]
) -> str | None:
    if not edits:
        return text
    ordered = sorted(edits, key=lambda e: e[0], reverse=True)
    for index in range(1, len(ordered)):
        if ordered[index][1] > ordered[index - 1][0]:
            return None
    result = text
    for start, end, replacement in ordered:
        result = result[:start] + replacement + result[end:]
    return result


def _apply_case_flags(text: str, flags: list[dict]) -> str:
    spans = _word_spans(text)
    edits = []
    accepted: list[dict] = []
    for flag in flags:
        if flag.get("resolved") or flag.get("code") != "case_disagreement":
            continue
        suggested = flag.get("suggested")
        index = flag.get("token_index")
        if suggested not in _SIMPLE_CASE_PATTERNS:
            continue
        if not isinstance(index, int) or not (0 <= index < len(spans)):
            continue
        start, end, token = spans[index]
        replacement = _shape_word(token, suggested)
        if replacement == token:
            continue
        edits.append((start, end, replacement))
        accepted.append(flag)
    applied = _apply_span_edits(text, edits)
    if applied is None:
        return text
    for flag in accepted:
        flag["resolved"] = True
        flag["resolution"] = "case_consensus"
    return applied


def _caption_flags_remaining(text: str) -> set[str]:
    return {
        flag["detail"]
        for flag in _caption_case_flags(text)
        if flag.get("code") == "mixed_case_caption"
    }


def _apply_reread(
    text: str,
    flags: list[dict],
    reread,
    image_png: bytes | None,
    lexicon: frozenset[str] | None,
    lang: str,
) -> str:
    if reread is None or image_png is None:
        return text
    unresolved = [
        f
        for f in flags
        if not f.get("resolved")
        and f.get("code") in {"unknown_word", "case_disagreement"}
        and isinstance(f.get("token_index"), int)
    ]
    if not unresolved:
        return text
    try:
        result = reread(image_png)
    except Exception:
        return text
    if not isinstance(result, dict) or result.get("issues"):
        return text
    candidate = result.get("text") or ""
    if not candidate:
        return text
    if validate_subtitle_text(candidate, lang=lang):
        return text

    old_spans = _word_spans(text)
    new_spans = _word_spans(candidate)
    if len(old_spans) != len(new_spans):
        return text
    old_tokens = [tok for _, _, tok in old_spans]
    new_tokens = [tok for _, _, tok in new_spans]
    changed = {
        i for i, (old, new) in enumerate(zip(old_tokens, new_tokens)) if old != new
    }
    if not changed:
        return text
    target_indices = {f["token_index"] for f in unresolved}
    if not changed.issubset(target_indices):
        return text

    edits = []
    accepted_flags: list[dict] = []
    for index in sorted(changed):
        old = old_tokens[index]
        new = new_tokens[index]
        matched: list[dict] = []
        for flag in unresolved:
            if flag.get("token_index") != index:
                continue
            if flag.get("code") == "unknown_word":
                if (
                    lexicon
                    and old.casefold() not in lexicon
                    and new.casefold() in lexicon
                    and new.isalpha()
                ):
                    matched.append(flag)
            elif flag.get("code") == "case_disagreement":
                if new != old and new.casefold() == old.casefold():
                    matched.append(flag)
        if not matched:
            return text
        accepted_flags.extend(matched)
        start, end, _ = old_spans[index]
        edits.append((start, end, new))
    applied = _apply_span_edits(text, edits)
    if applied is None:
        return text
    for flag in accepted_flags:
        flag["resolved"] = True
        flag["resolution"] = "targeted_reread"
    return applied


def verify_flagged_cue(
    text: str,
    flags: list[dict],
    *,
    image_png: bytes | None = None,
    lexicon: frozenset[str] | None = None,
    reread: Callable[[bytes], dict] | None = None,
    lang: str = "en",
) -> tuple[str, list[dict]]:
    """Resolve review flags with source evidence; leave ambiguous flags intact."""
    review = [dict(flag) for flag in flags]
    for flag in review:
        flag.setdefault("resolved", False)
        flag.setdefault("resolution", "")

    # Case consensus (only when both/available engines agree on a casing).
    text = _apply_case_flags(text, review)

    # Offline caption flags that no longer apply after case repairs are resolved.
    if any(f.get("code") == "mixed_case_caption" for f in review):
        remaining = _caption_flags_remaining(text)
        for flag in review:
            if flag.get("code") == "mixed_case_caption" and flag["detail"] not in remaining:
                flag["resolved"] = True
                flag["resolution"] = "case_consensus"

    # Bitmap-backed punctuation verification for flagged cues only.
    if image_png is not None and any(
        f.get("code") in _BITMAP_PUNCT_CODES for f in review
    ):
        detected = detect_bitmap_punctuation(image_png)
        if detected is not None:
            sequence = _punctuation_sequence(text, ".,")
            consensus = next(
                (f for f in review if f.get("code") == "consensus_punct"),
                None,
            )
            allowed = None
            if consensus is not None and consensus.get("candidates") is not None:
                allowed = {sequence}
                allowed.update(consensus["candidates"])
            if len(sequence) == len(detected) and (
                allowed is None or detected in allowed
            ):
                replaced = _replace_punctuation_chars(text, detected)
                if replaced is not None:
                    text = replaced
                    for flag in review:
                        if flag.get("code") in _BITMAP_PUNCT_CODES:
                            flag["resolved"] = True
                            flag["resolution"] = "bitmap_punctuation"

    # Focused source-bitmap re-read for unresolved word/case flags.
    text = _apply_reread(text, review, reread, image_png, lexicon, lang)
    return text, review


__all__ = [
    "REVIEW_PROMPT",
    "detect_bitmap_punctuation",
    "load_offline_lexicon",
    "offline_anomaly_flags",
    "structured_consensus_flags",
    "verify_flagged_cue",
]
