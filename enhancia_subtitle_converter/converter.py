"""Subtitle conversion pipeline with cue-level checkpoints.

The worker calls :func:`run_conversion`; all progress is persisted under the configured state
directory so a paused or interrupted job can resume without repeating completed cues.
"""
from __future__ import annotations

import base64
import contextlib
import difflib
import glob
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import time
import unicodedata
import urllib.request
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from enum import Enum
from pathlib import Path

from .config import Config
from .control import JobControl
from .jobspec import JobOptions, ResolvedJob, resolve_submission
from .text_cleanup import (
    CleanedCue,
    clean_cue,
    format_subtitle_text,
    validate_subtitle_text,
)
from .verification import (
    REVIEW_PROMPT,
    load_offline_lexicon,
    offline_anomaly_flags,
    structured_consensus_flags,
    verify_flagged_cue,
)
from .utils import (
    publish_file,
    read_json,
    remove_path,
    write_json_atomic,
    write_text_atomic,
)

MODEL_NAME = "qwen3vl_8b"
ICE_TRANS = str.maketrans({"þ": "p", "ð": "d", "ô": "d"})
MAX_CONSENSUS_GROUP = 4
RETRY_PROMPT = (
    "Transcribe the subtitle text in this image exactly as written. "
    "Reply with only the transcription, no commentary. Use <i>...</i> for italics. "
    "The language is {language}."
)


def _load_media_deps():
    try:
        import cv2
        import numpy
        from pgsrip.formats import vobsub
    except Exception as exc:  # pragma: no cover - environment error
        raise RuntimeError(
            "media dependencies missing: install requirements.txt "
            "(opencv-python-headless, numpy, pgsrip)"
        ) from exc
    return cv2, numpy, vobsub

# Latin- and Greek-script languages covered by default ("Western" scope).
# Each entry: (display name, ISO 639-1 code or None, ISO 639-2/3 aliases).
_LATIN_GREEK_LANGUAGES = [
    ("Afrikaans", "af", ("afr",)),
    ("Albanian", "sq", ("sqi", "alb")),
    ("Aragonese", "an", ("arg",)),
    ("Asturian", None, ("ast",)),
    ("Basque", "eu", ("eus", "baq")),
    ("Bosnian", "bs", ("bos",)),
    ("Breton", "br", ("bre",)),
    ("Catalan", "ca", ("cat",)),
    ("Cebuano", None, ("ceb",)),
    ("Corsican", "co", ("cos",)),
    ("Croatian", "hr", ("hrv",)),
    ("Czech", "cs", ("ces", "cze")),
    ("Danish", "da", ("dan",)),
    ("Dutch", "nl", ("nld", "dut")),
    ("English", "en", ("eng",)),
    ("Esperanto", "eo", ("epo",)),
    ("Estonian", "et", ("est",)),
    ("Faroese", "fo", ("fao",)),
    ("Filipino", None, ("fil",)),
    ("Finnish", "fi", ("fin",)),
    ("French", "fr", ("fra", "fre")),
    ("Frisian", "fy", ("fry",)),
    ("Galician", "gl", ("glg",)),
    ("German", "de", ("deu", "ger")),
    ("Greek", "el", ("ell", "gre")),
    ("Hausa", "ha", ("hau",)),
    ("Hawaiian", None, ("haw",)),
    ("Hungarian", "hu", ("hun",)),
    ("Icelandic", "is", ("isl", "ice")),
    ("Ido", "io", ("ido",)),
    ("Indonesian", "id", ("ind",)),
    ("Interlingua", "ia", ("ina",)),
    ("Irish", "ga", ("gle",)),
    ("Italian", "it", ("ita",)),
    ("Javanese", "jv", ("jav",)),
    ("Latin", "la", ("lat",)),
    ("Latvian", "lv", ("lav",)),
    ("Lithuanian", "lt", ("lit",)),
    ("Luxembourgish", "lb", ("ltz",)),
    ("Malay", "ms", ("msa", "may")),
    ("Maltese", "mt", ("mlt",)),
    ("Maori", "mi", ("mri", "mao")),
    ("Norwegian", "no", ("nor",)),
    ("Norwegian Bokmål", "nb", ("nob",)),
    ("Norwegian Nynorsk", "nn", ("nno",)),
    ("Occitan", "oc", ("oci",)),
    ("Polish", "pl", ("pol",)),
    ("Portuguese", "pt", ("por",)),
    ("Romanian", "ro", ("ron", "rum")),
    ("Romansh", "rm", ("roh",)),
    ("Samoan", "sm", ("smo",)),
    ("Sardinian", "sc", ("srd",)),
    ("Scottish Gaelic", "gd", ("gla",)),
    ("Slovak", "sk", ("slk", "slo")),
    ("Slovenian", "sl", ("slv",)),
    ("Somali", "so", ("som",)),
    ("Spanish", "es", ("spa",)),
    ("Swahili", "sw", ("swa",)),
    ("Swedish", "sv", ("swe",)),
    ("Tagalog", "tl", ("tgl",)),
    ("Turkish", "tr", ("tur",)),
    ("Vietnamese", "vi", ("vie",)),
    ("Welsh", "cy", ("cym", "wel")),
    ("Wolof", "wo", ("wol",)),
    ("Xhosa", "xh", ("xho",)),
    ("Yoruba", "yo", ("yor",)),
    ("Zulu", "zu", ("zul",)),
]

# Non-Western languages kept here for names/all_languages conversions.
_OTHER_LANGUAGES = [
    ("Arabic", "ar", ("ara",)),
    ("Bengali", "bn", ("ben",)),
    ("Bulgarian", "bg", ("bul",)),
    ("Chinese", "zh", ("zho", "chi")),
    ("Hebrew", "he", ("heb",)),
    ("Hindi", "hi", ("hin",)),
    ("Japanese", "ja", ("jpn",)),
    ("Korean", "ko", ("kor",)),
    ("Persian", "fa", ("fas", "per")),
    ("Russian", "ru", ("rus",)),
    ("Thai", "th", ("tha",)),
    ("Ukrainian", "uk", ("ukr",)),
    ("Urdu", "ur", ("urd",)),
]


def _build_language_tables():
    lang_names = {"": "Undetermined", "und": "Undetermined"}
    iso_codes = {}
    western = set()
    latin_italic = set()
    for name, iso2, codes in _LATIN_GREEK_LANGUAGES:
        canonical = iso2 or codes[0]
        for code in codes:
            lang_names[code] = name
            iso_codes[code] = canonical
            western.add(code)
        if iso2:
            lang_names[iso2] = name
            iso_codes[iso2] = canonical
            western.add(iso2)
        if canonical != "el":
            latin_italic.add(canonical)
    for name, iso2, codes in _OTHER_LANGUAGES:
        canonical = iso2 or codes[0]
        for code in codes + ((iso2,) if iso2 else ()):
            lang_names[code] = name
            iso_codes[code] = canonical
    return lang_names, iso_codes, western, latin_italic


LANG_NAMES, ISO_CODES, WESTERN_LANGS, LATIN_ITALIC_ISO = _build_language_tables()


def _log(msg: str) -> None:
    print(msg, flush=True)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "movie"


def _safe_filename_part(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("._")
    return cleaned or "und"


def _lang_name(code: str) -> str:
    return LANG_NAMES.get((code or "").lower(), code or "English")


def _iso_code(code: str) -> str:
    c = (code or "").lower()
    return ISO_CODES.get(c, c)


def _norm_word(word: str) -> str:
    return re.sub(r"[^\w]", "", word.casefold())


def _markup_words(tokens) -> str:
    parts = []
    last = len(tokens) - 1
    for i, (word, italic) in enumerate(tokens):
        if i > 0:
            parts.append(" ")
        if italic and (i == 0 or not tokens[i - 1][1]):
            parts.append("<i>")
        parts.append(word)
        if italic and (i == last or not tokens[i + 1][1]):
            parts.append("</i>")
    return "".join(parts)


def _parse_tagged_lines(lines):
    """Parse lines into per-line [(word, italic)], preserving punctuation attached to words."""
    out = []
    italic = False
    for line in lines:
        tokens = []
        buf = []
        word_italic = False
        for part in re.split(r"(</?i>)", line):
            if part == "<i>":
                italic = True
                continue
            if part == "</i>":
                italic = False
                continue
            for ch in part:
                if ch.isspace():
                    if buf:
                        tokens.append(("".join(buf), word_italic))
                        buf = []
                else:
                    if not buf:
                        word_italic = italic
                    buf.append(ch)
        if buf:
            tokens.append(("".join(buf), word_italic))
        out.append(tokens)
    return out


def _has_word_char(token: str) -> bool:
    return re.search(r"\w", token) is not None


def _similar_word(a: str, b: str) -> bool:
    """Whether two normalized OCR words are close enough to transfer style flags."""
    def norm(s: str) -> str:
        s = unicodedata.normalize("NFKD", s.casefold())
        s = "".join(ch for ch in s if not unicodedata.combining(ch))
        return re.sub(r"[^\w]", "", s)

    na, nb = norm(a), norm(b)
    if not na or not nb:
        return na == nb
    return difflib.SequenceMatcher(None, na, nb, autojunk=False).ratio() >= 0.5


def _clean_italic_markup(text: str) -> str:
    """Normalize nOCR-induced bracket and punctuation markup artifacts."""
    text = re.sub(r"<i>(\[[^<\n]*?)</i>(\s*\])", r"<i>\1\2</i>", text)
    text = re.sub(r"\]</i>(?=[A-Za-zÀ-ÿ])", "]</i> ", text)
    text = re.sub(r"\](?=[A-Za-zÀ-ÿ])", "] ", text)
    text = re.sub(r"<i>([-–—]+)</i>", r"\1", text)
    return text


def _normalize_nocr_lines(lines):
    """Repair common nOCR spacing/tag quirks before extracting italic flags."""
    out = []
    for line in lines:
        l = re.sub(r"(^|<i>)([-–—])(?=\S)", r"\1\2 ", line)
        l = re.sub(r"<i>(\[[^<\n]*?)</i>(\s*\])", r"<i>\1\2</i>", l)
        l = re.sub(r"\]</i>(?=[A-Za-zÀ-ÿ])", "]</i> ", l)
        l = re.sub(r"\](?=[A-Za-zÀ-ÿ])", "] ", l)
        out.append(l)
    return out


def _match_nocr_lines(nocr_map, starts, tolerance: int = 5):
    """Map cue starts to nOCR lines, tolerating seconv's 1 ms timestamp rounding."""
    keys = sorted(nocr_map)
    matched = {}
    j = 0
    for start in starts:
        while j < len(keys) and keys[j] < start - tolerance:
            j += 1
        if j < len(keys) and abs(keys[j] - start) <= tolerance:
            matched[start] = nocr_map[keys[j]]
            j += 1
    return matched


def _restore_italics_text(text: str, nocr_lines, lang_iso: str) -> str:
    """Merge nOCR word-level italic flags into formatted subtitle text."""
    text = _clean_italic_markup(text)
    if lang_iso not in LATIN_ITALIC_ISO or not nocr_lines:
        return text
    nocr_lines = _normalize_nocr_lines(nocr_lines)
    nocr_lines_tokens = _parse_tagged_lines(nocr_lines)
    nocr_tokens = [t for line in nocr_lines_tokens for t in line]
    if not any(it for _, it in nocr_tokens):
        return text

    lines = text.split("\n")
    final_line_tokens = _parse_tagged_lines(lines)
    final_tokens = []
    for li, line_tokens in enumerate(final_line_tokens):
        final_tokens.extend((w, li, it) for w, it in line_tokens)
    if not final_tokens:
        return text
    flags = [it for _, _, it in final_tokens]
    if all(it for _, it in nocr_tokens):
        flags = [True] * len(flags)
    else:
        fw = [_norm_word(w) for w, _, _ in final_tokens]
        nw = [_norm_word(w) for w, _ in nocr_tokens]
        sm = difflib.SequenceMatcher(None, fw, nw, autojunk=False)
        rejected = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
                for k in range(i2 - i1):
                    nocr_word, nocr_italic = nocr_tokens[j1 + k]
                    word = final_tokens[i1 + k][0]
                    # Never transfer italics from a misread word/punctuation pair
                    # onto a standalone punctuation token (e.g. "-¿" misread).
                    if nocr_italic and (_has_word_char(word) or not _has_word_char(nocr_word)):
                        if tag == "replace" and not _similar_word(word, nocr_word):
                            rejected.append(i1 + k)
                            continue
                        flags[i1 + k] = True
        # Keep a misread word italic when it sits inside an italic run.
        changed = True
        while changed:
            changed = False
            for i in rejected:
                if flags[i]:
                    continue
                li = final_tokens[i][1]
                prev_it = i > 0 and final_tokens[i - 1][1] == li and flags[i - 1]
                next_it = (
                    i + 1 < len(flags)
                    and final_tokens[i + 1][1] == li
                    and flags[i + 1]
                )
                if prev_it or next_it:
                    flags[i] = True
                    changed = True
    out_lines = []
    pos = 0
    for line_tokens in final_line_tokens:
        toks = []
        for w, _ in line_tokens:
            toks.append((w, flags[pos]))
            pos += 1
        out_lines.append(_markup_words(toks) if toks else "")
    return _clean_italic_markup("\n".join(out_lines))


def _is_western_lang(code: str | None) -> bool:
    c = (code or "").strip().lower()
    # Unknown/undetermined tracks are kept rather than silently dropped.
    return c in ("", "und", "unknown") or c in WESTERN_LANGS


def _replacement_track_name(track: dict) -> str:
    """Preserve the original track name, or use the track's language name."""
    props = track.get("properties", {})
    name = (props.get("track_name") or "").strip()
    if name:
        return name
    lang = (props.get("language") or "").lower()
    return LANG_NAMES.get(lang, lang or "Undetermined")


def fmt_ts(ms) -> str:
    ms = max(0, int(round(ms)))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def mkvmerge_json(path, config: Config) -> dict:
    p = subprocess.run(
        [config.mkvmerge_bin, "-J", str(path)], capture_output=True, text=True
    )
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"mkvmerge -J failed: {p.stderr[-500:]}") from exc


class _StopConversion(Exception):
    """Internal signal: a stop was requested at a safe boundary."""


def _stop_process_group(proc) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if proc.poll() is not None:
            break
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=5)
            break
        except subprocess.TimeoutExpired:
            continue
    with contextlib.suppress(Exception):
        proc.communicate(timeout=1)


def _run_tool(
    cmd,
    control: JobControl | None = None,
    *,
    check: bool = True,
    capture_output: bool = False,
    text: bool = False,
    cwd: str | None = None,
    stdout=None,
    stderr=None,
):
    """Run a subprocess, aborting its process group when JobControl requests stop."""
    if control is not None and control.stop_requested:
        raise _StopConversion()
    if control is None:
        kwargs = {}
        if cwd is not None:
            kwargs["cwd"] = cwd
        if check:
            kwargs["check"] = True
        if capture_output:
            kwargs["capture_output"] = True
        else:
            if stdout is not None:
                kwargs["stdout"] = stdout
            if stderr is not None:
                kwargs["stderr"] = stderr
        if text:
            kwargs["text"] = True
        return subprocess.run(cmd, **kwargs)
    out_arg = subprocess.PIPE if capture_output else stdout
    err_arg = subprocess.PIPE if capture_output else stderr
    proc = subprocess.Popen(
        cmd,
        stdout=out_arg,
        stderr=err_arg,
        text=text,
        cwd=cwd,
        start_new_session=True,
    )
    try:
        while True:
            try:
                out, err = proc.communicate(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                if control.stop_requested:
                    _stop_process_group(proc)
                    raise _StopConversion()
        if check and proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode, cmd, output=out, stderr=err
            )
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    except BaseException:
        if proc.poll() is None:
            _stop_process_group(proc)
        raise


def mux_movie(
    config: Config,
    slug: str,
    src_path,
    records: list[dict],
    output_path,
    drop_ids=None,
    control: JobControl | None = None,
) -> dict:
    """Mux replacement SRT tracks into a new MKV and verify order/metadata.

    The muxed file is written to a sibling temporary file and published without
    overwriting an existing destination.
    """
    src = Path(src_path)
    output_path = Path(output_path)
    info = mkvmerge_json(src, config)
    tracks = info["tracks"]
    by_id = {t["id"]: t for t in tracks}
    dropped = set(drop_ids or [])
    repl = {}
    for r in records:
        tid = r["track_id"]
        if tid not in by_id:
            raise RuntimeError(f"{slug}: track {tid} not in {src}")
        track = by_id[tid]
        if track["type"] != "subtitles":
            raise RuntimeError(f"{slug}: track {tid} is {track['type']}, not subtitles")
        srt = Path(r["srt"])
        if not srt.exists():
            raise FileNotFoundError(srt)
        repl[tid] = dict(r, srt=srt, track=track)

    order = []
    srt_inputs = []
    next_file_id = 1
    for track in tracks:
        tid = track["id"]
        if tid in repl:
            order.append(f"{next_file_id}:0")
            srt_inputs.append((next_file_id, repl[tid]))
            next_file_id += 1
        elif tid in dropped:
            continue
        else:
            order.append(f"0:{tid}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"output already exists: {output_path}")
    tmp = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    cmd = [
        config.mkvmerge_bin,
        "-o",
        str(tmp),
        "--track-order",
        ",".join(order),
    ]
    kept_subs = sorted(
        t["id"]
        for t in tracks
        if t["type"] == "subtitles" and t["id"] not in repl and t["id"] not in dropped
    )
    if repl or dropped:
        if kept_subs:
            cmd += ["--subtitle-tracks", ",".join(str(i) for i in kept_subs)]
        else:
            cmd += ["--no-subtitles"]
    cmd.append(str(src))
    for _fid, rec in srt_inputs:
        props = rec["track"]["properties"]
        lang = rec["lang"] or props.get("language")
        cmd += ["--language", f"0:{lang}"]
        cmd += ["--track-name", f"0:{_replacement_track_name(rec['track'])}"]
        cmd += [
            "--default-track-flag",
            "0:" + ("1" if props.get("default_track") else "0"),
        ]
        cmd += [
            "--forced-display-flag",
            "0:" + ("1" if props.get("forced_track") else "0"),
        ]
        cmd += ["--sub-charset", "0:UTF-8", str(rec["srt"])]

    try:
        _log(
            f"muxing {slug} -> {output_path} ({len(repl)} subtitle tracks replaced, "
            f"{len(dropped)} dropped)"
        )
        p = _run_tool(
            cmd, control, check=False, capture_output=True, text=True
        )
        if p.returncode not in (0, 1):
            raise RuntimeError(
                f"mkvmerge failed ({p.returncode}):\n{p.stderr[-2000:]}\n{p.stdout[-1000:]}"
            )
        out_info = mkvmerge_json(tmp, config)
        out_tracks = out_info["tracks"]
        expected_tracks = [t for t in tracks if t["id"] not in dropped]
        problems = []
        if len(out_tracks) != len(expected_tracks):
            problems.append(
                f"track count {len(out_tracks)} != {len(expected_tracks)}"
            )
        for ot, nt in zip(expected_tracks, out_tracks):
            if ot["type"] != nt["type"]:
                problems.append(f"track order/type mismatch at {ot['id']}")
                continue
            op, np_ = ot["properties"], nt["properties"]
            if ot["id"] in repl:
                if nt["codec"] not in ("SubRip", "SubRip/SRT"):
                    problems.append(
                        f"track {ot['id']} codec is {nt['codec']}, expected SubRip"
                    )
                for key in ("language", "default_track", "forced_track", "track_name"):
                    expected = (
                        _replacement_track_name(ot)
                        if key == "track_name"
                        else op.get(key)
                    )
                    if expected != np_.get(key):
                        problems.append(
                            f"subtitle track {ot['id']} {key}: {expected!r} -> "
                            f"{np_.get(key)!r}"
                        )
            else:
                if ot["codec"] != nt["codec"]:
                    problems.append(
                        f"track {ot['id']} codec changed {ot['codec']} -> {nt['codec']}"
                    )
                for key in (
                    "language",
                    "default_track",
                    "forced_track",
                    "track_name",
                ):
                    if op.get(key) != np_.get(key):
                        problems.append(
                            f"track {ot['id']} {key}: {op.get(key)!r} -> "
                            f"{np_.get(key)!r}"
                        )
        if problems:
            raise RuntimeError("mux verification failed: " + "; ".join(problems))
        if control is not None and control.stop_requested:
            raise _StopConversion()
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(f"output already exists: {output_path}")
        publish_file(tmp, output_path)
        warnings = p.returncode == 1
        if warnings:
            _log(
                "  mkvmerge warnings:\n   "
                + "\n   ".join(p.stdout.strip().splitlines()[-3:])
            )
        return {"out": str(output_path), "warnings": warnings}
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise


# ---------------------------------------------------------------------------
# llama.cpp server management
# ---------------------------------------------------------------------------

def _health(url: str, timeout: float = 2.0) -> bool:
    try:
        req = urllib.request.Request(url.rstrip("/") + "/health")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


@contextlib.contextmanager
def _model_server(config: Config, work_dir, workers: int, control: JobControl | None = None):
    """Start the local llama-server for active OCR work and stop it on exit."""
    for label, path in (
        ("llama-server", config.llama_server_bin),
        ("model GGUF", config.model_path),
        ("mmproj GGUF", config.mmproj_path),
    ):
        if not Path(path).is_file():
            raise RuntimeError(f"{label} not found: {path}")
    log_path = Path(work_dir) / "llama-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    url = config.model_server_url
    cmd = [
        str(config.llama_server_bin),
        "-m",
        str(config.model_path),
        "--mmproj",
        str(config.mmproj_path),
        "-ngl",
        "99",
        "--jinja",
        "-np",
        str(max(1, workers)),
        "-c",
        "16384",
        "--temp",
        "0",
        "--host",
        config.model_server_host,
        "--port",
        str(config.model_server_port),
    ]
    _log(
        f"starting llama-server on {config.model_server_host}:{config.model_server_port} "
        f"({Path(config.model_path).name} + {Path(config.mmproj_path).name}) ..."
    )
    with open(log_path, "ab") as log_f:
        proc = subprocess.Popen(
            cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.time() + 180
            while time.time() < deadline:
                if control is not None and control.stop_requested:
                    raise _StopConversion()
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"llama-server exited ({proc.returncode}); see {log_path}"
                    )
                if _health(url):
                    yield
                    return
                time.sleep(0.25)
            raise RuntimeError(
                f"llama-server did not become healthy within 180 s; see {log_path}"
            )
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# OCR: direct VobSub bitmap -> PNG -> Qwen3-VL-8B
# ---------------------------------------------------------------------------

def _call_vision(url: str, png: bytes, prompt: str, timeout: float = 180.0) -> str:
    b64 = base64.b64encode(png).decode()
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]
    if prompt:
        content.append({"type": "text", "text": prompt})
    body = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 512,
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    return data["choices"][0]["message"].get("content") or ""


IDX_TS_RE = re.compile(
    r"^timestamp: (\d+):(\d+):(\d+):(\d+), filepos: ([0-9a-fA-F]+)\s*$"
)


def _read_idx_entries(idx_path: str):
    """Parse VobSub .idx header and [(start_ms, filepos), ...] cue entries."""
    header = []
    entries = []
    with open(idx_path, encoding="latin-1") as f:
        for line in f:
            m = IDX_TS_RE.match(line)
            if m:
                h, mi, s, ms = map(int, m.groups()[:4])
                entries.append((h * 3600000 + mi * 60000 + s * 1000 + ms,
                                int(m.group(5), 16)))
            elif not entries:
                header.append(line)
    return header, entries


def _write_idx_subset(idx_path: str, missing_indices, out_dir: str, tag: str) -> str:
    """Write a VobSub .idx/.sub pair containing only the selected cue indices."""
    header, entries = _read_idx_entries(idx_path)
    sub_path = idx_path[:-4] + ".sub"
    sub_data = Path(sub_path).read_bytes()
    ends = [
        entries[i + 1][1] if i + 1 < len(entries) else len(sub_data)
        for i in range(len(entries))
    ]
    out_prefix = os.path.join(out_dir, f"missing_{tag}_{uuid.uuid4().hex[:8]}")
    out_sub = bytearray()
    out_lines = list(header)
    for i in missing_indices:
        ts, pos = entries[i]
        new_pos = len(out_sub)
        out_sub += sub_data[pos:ends[i]]
        h, rem = divmod(ts, 3600000)
        mi, rem = divmod(rem, 60000)
        s, ms = divmod(rem, 1000)
        out_lines.append(
            f"timestamp: {h:02d}:{mi:02d}:{s:02d}:{ms:03d}, filepos: {new_pos:09x}\n"
        )
    with open(out_prefix + ".idx", "w", encoding="latin-1") as f:
        f.writelines(out_lines)
    with open(out_prefix + ".sub", "wb") as f:
        f.write(out_sub)
    return out_prefix + ".idx"


def _bitmap_to_png(bitmap, cv2, numpy):
    """Encode a pgsrip bitmap (0 = ink, 255 = background) as a padded PNG."""
    arr = bitmap.astype(numpy.uint8)
    h, w = arr.shape
    # Small DVD glyphs are hard for the VLM at native raster size; enlarge
    # small cues 2x (nearest-neighbour keeps the binary glyph edges intact).
    if max(h, w) * 2 <= 1024:
        arr = cv2.resize(arr, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    img = cv2.copyMakeBorder(arr, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    ok, enc = cv2.imencode(".png", img)
    return enc.tobytes() if ok else None


def _read_vobsub_images(idx_path: str, sub_path: str):
    """Decode a VobSub track into [(start_ms, end_ms, png_bytes), ...]."""
    cv2, numpy, vobsub = _load_media_deps()
    old_disable = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        items = vobsub.read_items(
            Path(idx_path).read_bytes(), Path(sub_path).read_bytes(), 0, idx_path
        )
    finally:
        logging.disable(old_disable)
    out = []
    for it in items:
        bmp = it.bitmap
        if bmp is None or bmp.size == 0:
            continue
        png = _bitmap_to_png(bmp, cv2, numpy)
        if png is None:
            continue
        out.append((int(it.start), int(it.end), png))
    return out


def _ocr_image(
    url: str,
    png: bytes,
    prompt_tpl: str,
    lang_code: str,
    lang_name: str,
    model: str = MODEL_NAME,
) -> dict:
    prompt = prompt_tpl.replace("{language}", lang_name)
    retry = RETRY_PROMPT.replace("{language}", lang_name)
    best: CleanedCue | None = None
    last_error = ""
    current_prompt = prompt
    for _attempt in range(2):
        try:
            raw = _call_vision(url, png, current_prompt)
            res = clean_cue(model, raw, lang=lang_code)
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            continue
        if best is None or (res.ok and not best.ok) or (
            not res.ok and not best.ok and len(res.issues) < len(best.issues)
        ):
            best = res
        if res.ok:
            break
        current_prompt = retry
    if best is None:
        best = CleanedCue("", ("request_error",))
    return {"text": best.text, "issues": list(best.issues), "error": last_error}


# ---------------------------------------------------------------------------
# Fallback for tracks pgsrip cannot decode (some MakeMKV forced VobSub tracks)
# ---------------------------------------------------------------------------

TS_RE = re.compile(r"^(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")


def _parse_srt_keep_tags(path: str):
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        raw = f.read().replace("\r\n", "\n")
    lines = raw.split("\n")
    cues = []
    cur = None
    for i, raw_line in enumerate(lines):
        line = raw_line.strip()
        m = TS_RE.match(line)
        if m:
            if cur:
                cues.append(cur)
            g = list(map(int, m.groups()))
            start = g[0] * 3600000 + g[1] * 60000 + g[2] * 1000 + g[3]
            end = g[4] * 3600000 + g[5] * 60000 + g[6] * 1000 + g[7]
            cur = {"start": start, "end": end, "lines": []}
        elif cur is not None and line:
            # Only skip a numeric sequence line when it sits immediately
            # before the next timestamp; numeric-only dialogue must survive.
            if (
                line.isdigit()
                and i + 1 < len(lines)
                and TS_RE.match(lines[i + 1].strip())
            ):
                continue
            cur["lines"].append(line)
    if cur:
        cues.append(cur)
    return [{"start": c["start"], "end": c["end"], "text": "\n".join(c["lines"])} for c in cues]


def _nocr_cues(
    idx_path: str,
    work_dir: str,
    config: Config,
    control: JobControl | None = None,
):
    """Run Subtitle Edit nOCR quickly to obtain word-level italic flags."""
    seconv = Path(config.seconv_bin)
    nocr_db = Path(config.nocr_db)
    if not (seconv.exists() and nocr_db.exists()):
        return {}
    tmp = os.path.join(work_dir, "nocr_" + uuid.uuid4().hex[:10])
    os.makedirs(tmp, exist_ok=True)
    cmd = [
        str(seconv),
        str(idx_path),
        "subrip",
        "--ocr-engine:nocr",
        f"--ocr-db:{nocr_db}",
        "--overwrite",
        f"--output-folder:{tmp}",
    ]
    try:
        _run_tool(
            cmd,
            control,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            cwd=str(seconv.resolve().parent.parent.parent),
        )
        srts = glob.glob(os.path.join(tmp, "*.srt"))
        if len(srts) != 1:
            return {}
        return {
            c["start"]: c["text"].split("\n")
            for c in _parse_srt_keep_tags(srts[0])
        }
    except _StopConversion:
        raise
    except Exception as exc:  # noqa: BLE001
        _log(f"  WARN nOCR italic pass failed: {exc}")
        return {}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _recognize_seconv(
    idx_path,
    config: Config,
    url: str,
    prompt_file,
    lang_code: str,
    lang_name: str,
    model: str,
    work_dir: str,
    control: JobControl | None = None,
):
    seconv = Path(config.seconv_bin)
    tmp = os.path.join(work_dir, "seconv_" + uuid.uuid4().hex[:10])
    os.makedirs(tmp, exist_ok=True)
    args = [
        str(seconv),
        str(idx_path),
        "subrip",
        "--ocr-engine:llamacpp",
        f"--ocr-url:{url}",
        f"--ocr-language:{lang_name}",
        "--overwrite",
        f"--output-folder:{tmp}",
    ]
    if prompt_file and os.path.exists(prompt_file):
        args.append(f"--ocr-prompt:{prompt_file}")
    try:
        _run_tool(
            args,
            control,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(seconv.resolve().parent.parent.parent),
        )
        srts = glob.glob(os.path.join(tmp, "*.srt"))
        if len(srts) != 1:
            raise RuntimeError(f"seconv produced {len(srts)} SRT files")
        raw_cues = _parse_srt_keep_tags(srts[0])
        out = []
        for cue in raw_cues:
            res = clean_cue(model, cue["text"], lang=lang_code)
            out.append(
                {
                    "start": cue["start"],
                    "end": cue["end"],
                    "text": res.text,
                    "issues": list(res.issues),
                    "error": "",
                }
            )
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# SRT + movie processing
# ---------------------------------------------------------------------------

def _fallback_invalid_text(text: str, nocr_lines, lang_iso: str):
    """Use a validated nOCR transcription when model text still fails validation."""
    issues = validate_subtitle_text(text, lang=lang_iso)
    if issues and nocr_lines:
        cand = _clean_italic_markup(format_subtitle_text("\n".join(nocr_lines)))
        if not validate_subtitle_text(cand, lang=lang_iso):
            return cand, []
    return text, issues


TOKEN_RE = re.compile(r"[\w\u00c0-\u024f]+(?:['’\-][\w\u00c0-\u024f]+)*")
TAG_RE = re.compile(r"<[^>]+>")


def _fold_token(word: str) -> str:
    s = unicodedata.normalize("NFKD", word.casefold())
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def _word_spans(text: str):
    masked = TAG_RE.sub(lambda m: " " * len(m.group(0)), text)
    return [(m.start(), m.end(), m.group(0)) for m in TOKEN_RE.finditer(masked)]


def _rapidocr_cues(
    idx_path: str,
    sub_path: str,
    work_dir: str,
    config: Config,
    control: JobControl | None = None,
):
    """Run the CPU RapidOCR engine on one VobSub track for consensus checking."""
    pgsrip = Path(config.pgsrip_bin)
    if not pgsrip.exists():
        return {}
    tmp = os.path.join(work_dir, "rapid_" + uuid.uuid4().hex[:10])
    os.makedirs(tmp, exist_ok=True)
    try:
        stem = "track"
        shutil.copy(idx_path, os.path.join(tmp, stem + ".idx"))
        if os.path.exists(sub_path):
            shutil.copy(sub_path, os.path.join(tmp, stem + ".sub"))
        cmd = [
            str(pgsrip),
            "rip",
            os.path.join(tmp, stem + ".idx"),
            "--force",
            "--no-post-processor",
            "--engine",
            "rapidocr",
            "--rapidocr-model",
            "medium",
            "--rapidocr-dir",
            str(config.rapidocr_dir),
            "--no-rapidocr-download",
        ]
        p = _run_tool(
            cmd, control, check=False, capture_output=True, text=True
        )
        if p.returncode != 0:
            _log(
                f"  WARN RapidOCR consensus pass failed: "
                f"{(p.stderr or p.stdout)[-300:]}"
            )
            return {}
        srts = glob.glob(os.path.join(tmp, "*.srt"))
        if len(srts) != 1:
            return {}
        return {
            c["start"]: c["text"].split("\n")
            for c in _parse_srt_keep_tags(srts[0])
        }
    except _StopConversion:
        raise
    except Exception as exc:  # noqa: BLE001
        _log(f"  WARN RapidOCR consensus pass failed: {exc}")
        return {}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _cmp_token(word: str, lang_iso: str) -> str:
    s = _fold_token(word)
    if lang_iso == "is":
        s = s.translate(ICE_TRANS)
    return s


def _diacritic_count(word: str) -> int:
    return sum(1 for ch in unicodedata.normalize("NFKD", word) if unicodedata.combining(ch))


def _confusable_skip(qj: str, rj: str, nj: str, lang_iso: str) -> bool:
    if len(qj) != len(rj):
        return False
    diffs = [i for i, (a, b) in enumerate(zip(qj, rj)) if a != b]
    if not diffs:
        return False
    il = set("iIlL1|")
    if any(qj[i] in il and rj[i] in il for i in diffs):
        if 0 in diffs:
            return True
        # Internal I/l differences are only trusted when nOCR supports the
        # exact same letters at every changed position.
        if any(
            i >= len(nj) or nj[i] != rj[i]
            for i in diffs
            if qj[i] in il and rj[i] in il
        ):
            return True
    for i in diffs:
        pair = {qj[i], rj[i]}
        if pair <= set("o0O"):
            return True
        if lang_iso == "is" and pair <= set("pbPB"):
            return True
    return False

def _restore_icelandic_special(q: str, candidate: str, lang_iso: str) -> str:
    if lang_iso != "is":
        return candidate
    qw, cw = q.split(), candidate.split()
    if not qw or not cw:
        return candidate
    if len(qw) == len(cw):
        for idx, (qword, cword) in enumerate(zip(qw, cw)):
            if len(qword) == len(cword):
                chars = list(cword)
                for i, (a, b) in enumerate(zip(qword, cword)):
                    if a in "þÞ" and b.lower() in "pb":
                        chars[i] = a
                    elif a in "ðÐ" and b.lower() in "dô":
                        chars[i] = a
                cw[idx] = "".join(chars)
            elif qword[:1] in "þÞ" and cword[:1].lower() in "pb":
                cw[idx] = qword[0] + cword[1:]
    elif qw[0][:1] in "þÞ" and cw[0][:1].lower() in "pb":
        cw[0] = qw[0][0] + cw[0][1:]
    return " ".join(cw)


def _consensus_token_fix(q: str, r: str, n: str, lang_iso: str = "en"):
    """Return the agreed secondary spelling when RapidOCR and nOCR beat Qwen."""
    qf, rf, nf = _fold_token(q), _fold_token(r), _fold_token(n)
    if not qf or not rf or not nf:
        return None
    qc_t, rc_t, nc_t = _cmp_token(q, lang_iso), _cmp_token(r, lang_iso), _cmp_token(n, lang_iso)
    qj, rj, nj = "".join(qc_t.split()), "".join(rc_t.split()), "".join(nc_t.split())
    if not qj or not rj or not nj:
        return None
    rn_sim = difflib.SequenceMatcher(None, rj, nj, autojunk=False).ratio()
    qn_sim = difflib.SequenceMatcher(None, qj, nj, autojunk=False).ratio()
    if rn_sim < 0.8:
        return None
    n_q, n_r, n_n = len(q.split()), len(r.split()), len(n.split())
    if n_r == n_q:
        chosen = r
    elif n_n == n_q:
        chosen = n
    else:
        chosen = r
    q_special = qf.count("þ") + qf.count("ð")
    r_special = rf.count("þ") + rf.count("ð")

    if qj == rj:
        if q == chosen:
            return None
        # Protect Qwen's Icelandic thorn/eth when the other engines omitted them.
        if q_special > r_special:
            return None
        if r_special > q_special:
            return _restore_icelandic_special(q, chosen, lang_iso)
        qs, rs, ns = (
            " ".join(q.casefold().split()),
            " ".join(r.casefold().split()),
            " ".join(n.casefold().split()),
        )
        if qs.replace(" ", "") == rs.replace(" ", "") and qs != rs:
            qt, nt = qs.split(), ns.split()
            # Respect Qwen's spacing when nOCR keeps the same word lengths
            # at the same positions (allowing its OCR letter errors). Only
            # repair an unstable boundary such as "forstyr rer" vs
            # "forstyrrer" where nOCR split it differently ("forsty er").
            if len(qt) == len(nt) and all(
                len(a) == len(b) for a, b in zip(qt, nt)
            ):
                return None
            return _restore_icelandic_special(q, r, lang_iso)
        srn = difflib.SequenceMatcher(None, rs, ns, autojunk=False).ratio()
        sqn = difflib.SequenceMatcher(None, qs, ns, autojunk=False).ratio()
        if srn < 0.8 or srn <= sqn + 1e-9:
            return None
        if _diacritic_count(r) > _diacritic_count(q):
            return _restore_icelandic_special(q, chosen, lang_iso)
        return None

    # Different letters: require nOCR to actually favor RapidOCR's reading.
    if qj == nj or rn_sim <= qn_sim + 1e-9:
        return None
    sim_qr = difflib.SequenceMatcher(None, qj, rj, autojunk=False).ratio()
    if sim_qr < 0.5 and (rj != nj or sim_qr < 0.25):
        return None
    if _confusable_skip(qj, rj, nj, lang_iso):
        return None
    return _restore_icelandic_special(q, chosen, lang_iso)

def _align_token_groups(qtoks, rtoks, lang_iso: str):
    """Align token sequences allowing 1:1 matches, merges and splits."""
    qc = [_cmp_token(w, lang_iso) for w in qtoks]
    rc = [_cmp_token(w, lang_iso) for w in rtoks]
    n, m = len(qc), len(rc)
    if n == 0 or m == 0:
        return []
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bp = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best = -1.0
            op = None
            if i > 0:
                best = dp[i - 1][j]
                op = ("sq", 1, 0)
            if j > 0 and dp[i][j - 1] > best:
                best = dp[i][j - 1]
                op = ("sr", 0, 1)
            for a in range(1, min(MAX_CONSENSUS_GROUP, i) + 1):
                qs = "".join(qc[i - a : i])
                if not qs:
                    continue
                for b in range(1, min(MAX_CONSENSUS_GROUP, j) + 1):
                    rs = "".join(rc[j - b : j])
                    if not rs:
                        continue
                    if a == 1 and b == 1 and qc[i - 1] == rc[j - 1]:
                        sim = 1.0
                    else:
                        sim = difflib.SequenceMatcher(
                            None, qs, rs, autojunk=False
                        ).ratio()
                    if sim < 0.45 or ((a > 1 or b > 1) and sim < 0.55):
                        continue
                    score = dp[i - a][j - b] + sim + 0.03 * (a + b - 2)
                    if score > best + 1e-9:
                        best = score
                        op = ("m", a, b)
            dp[i][j] = best
            bp[i][j] = op
    groups = []
    i, j = n, m
    while i > 0 or j > 0:
        op = bp[i][j]
        if op is None:
            break
        if op[0] == "sq":
            i -= 1
        elif op[0] == "sr":
            j -= 1
        else:
            _, a, b = op
            groups.append((i - a, i, j - b, j))
            i -= a
            j -= b
    groups.reverse()
    return groups


def _find_nocr_match(ntoks, r_text: str, lang_iso: str):
    nc = [_cmp_token(w, lang_iso) for w in ntoks]
    rj = "".join(_cmp_token(r_text, lang_iso).split())
    best = (0.0, None)
    for i in range(len(nc)):
        s = ""
        for k in range(i, min(len(nc), i + MAX_CONSENSUS_GROUP)):
            s += nc[k]
            if not s:
                continue
            sim = difflib.SequenceMatcher(None, rj, s, autojunk=False).ratio()
            if sim > best[0]:
                best = (sim, " ".join(ntoks[i : k + 1]))
    return best[1] if best[0] >= 0.8 else None


def _repair_from_consensus(cues, rapid_by_start, nocr_by_start, lang_iso: str) -> int:
    repaired = 0
    for c in cues:
        start = c["start"]
        rlines = rapid_by_start.get(start)
        nlines = nocr_by_start.get(start)
        if not rlines or not nlines:
            continue
        qspans = _word_spans(c["text"])
        if not qspans:
            continue
        rtoks = [w for _, _, w in _word_spans("\n".join(rlines))]
        ntoks = [w for _, _, w in _word_spans("\n".join(nlines))]
        qtoks = [w for _, _, w in qspans]
        groups = _align_token_groups(qtoks, rtoks, lang_iso)
        if sum(i2 - i1 for i1, i2, _, _ in groups) != len(qtoks) or sum(
            j2 - j1 for _, _, j1, j2 in groups
        ) != len(rtoks):
            continue
        repl = []
        for i1, i2, j1, j2 in groups:
            qtext = " ".join(qtoks[i1:i2])
            rtext = " ".join(rtoks[j1:j2])
            if qtext == rtext:
                continue
            ntext = _find_nocr_match(ntoks, rtext, lang_iso)
            if ntext is None:
                continue
            fix = _consensus_token_fix(qtext, rtext, ntext, lang_iso)
            if fix is None or fix == qtext:
                continue
            repl.append((qspans[i1][0], qspans[i2 - 1][1], fix))
        if not repl:
            continue
        new_text = c["text"]
        for s, e, fix in reversed(repl):
            new_text = new_text[:s] + fix + new_text[e:]
        new_text = _clean_italic_markup(format_subtitle_text(new_text))
        if validate_subtitle_text(new_text, lang=lang_iso):
            continue
        if new_text != c["text"]:
            c["text"] = new_text
            repaired += 1
    return repaired


def _write_srt(path, cues) -> int:
    kept = 0
    blocks = []
    for cue in cues:
        text = (cue.get("text") or "").strip()
        if not text:
            continue
        kept += 1
        blocks.append(
            f"{kept}\n{fmt_ts(cue['start'])} --> {fmt_ts(cue['end'])}\n{text}\n"
        )
    write_text_atomic(Path(path), "\n".join(blocks))
    return kept


def _select_tracks(tracks, options: JobOptions):
    subs = [
        t
        for t in tracks
        if t["type"] == "subtitles"
        and str(t.get("codec", "")).lower() == "vobsub"
    ]
    if options.tracks is not None:
        wanted = {str(x) for x in options.tracks}
        subs = [t for t in subs if str(t["id"]) in wanted]
    if options.langs is not None:
        wanted_langs = {x.lower() for x in options.langs}
        subs = [
            t
            for t in subs
            if str(t["properties"].get("language", "")).lower() in wanted_langs
        ]
    elif options.tracks is None and not options.all_languages:
        # Only Western scripts (Latin + Greek) are in scope by default.
        subs = [
            t for t in subs if _is_western_lang(t["properties"].get("language"))
        ]
    return subs


def _non_western_drop_ids(info, options: JobOptions, selected_ids):
    if options.keep_non_western:
        return []
    return [
        t["id"]
        for t in info["tracks"]
        if t["type"] == "subtitles"
        and not _is_western_lang(t["properties"].get("language"))
        and t["id"] not in selected_ids
    ]


def _assign_images_to_entries(images, expected_entries):
    """Map decoded images to source idx entries; report undecodable entries."""
    images = sorted(images, key=lambda item: item[0])
    image_map: dict[int, tuple] = {}
    j = 0
    for i, (start, _pos) in enumerate(expected_entries):
        while j < len(images) and images[j][0] < start - 10:
            j += 1
        if j < len(images) and abs(images[j][0] - start) <= 10:
            image_map[i] = images[j]
            j += 1
    missing = [i for i in range(len(expected_entries)) if i not in image_map]
    return image_map, missing


class _Checkpoint:
    def __init__(self, path: Path, job_id: str):
        self.path = path
        try:
            data = read_json(path)
        except (OSError, ValueError, TypeError):
            data = None
        if (
            not isinstance(data, dict)
            or data.get("version") != 1
            or data.get("job_id") != job_id
            or not isinstance(data.get("tracks"), dict)
        ):
            data = {
                "version": 1,
                "job_id": job_id,
                "elapsed_seconds": 0.0,
                "tracks": {},
            }
        self.data = data

    def track(self, track_id: int, lang: str, iso: str) -> dict:
        state = self.data["tracks"].setdefault(str(track_id), {})
        state.setdefault("lang", lang)
        state.setdefault("iso", iso)
        state["cues"] = state.get("cues") or {}
        state["nocr"] = state.get("nocr") or {}
        state["rapid"] = state.get("rapid") or {}
        state["nocr_done"] = bool(state.get("nocr_done", False))
        state["rapid_done"] = bool(state.get("rapid_done", False))
        return state

    def save(self) -> None:
        write_json_atomic(self.path, self.data)

    @property
    def completed_cues(self) -> int:
        return sum(len(t.get("cues", {})) for t in self.data["tracks"].values())


def _track_cues(track_state: dict) -> list[dict]:
    return sorted(track_state["cues"].values(), key=lambda c: c["start"])


def _align_times(start: int, end: int, expected_start: int, label: str):
    delta = expected_start - start
    if abs(delta) > 10:
        raise RuntimeError(f"{label}: cue timestamp mismatch {start} vs {expected_start}")
    return expected_start, end + delta


def _finalize_cue(
    start: int,
    end: int,
    text: str,
    issues,
    iso: str,
    options: JobOptions,
    nocr_by_start: dict,
    rapid_by_start: dict,
    *,
    image_png: bytes | None = None,
    lexicon: frozenset[str] | None = None,
    reread=None,
) -> dict:
    text = text or ""
    issues = list(issues or [])
    if iso in LATIN_ITALIC_ISO:
        nocr_lines = nocr_by_start.get(start)
        if not options.no_nocr_italics and nocr_lines:
            text = _restore_italics_text(text, nocr_lines, iso)
        text = _clean_italic_markup(text)
        text, issues = _fallback_invalid_text(text, nocr_lines, iso)
        cue = {"start": start, "end": end, "text": text, "issues": list(issues)}
        if not options.no_consensus and rapid_by_start and nocr_by_start:
            _repair_from_consensus([cue], rapid_by_start, nocr_by_start, iso)
            cue["issues"] = list(validate_subtitle_text(cue["text"], lang=iso))
        if not options.no_consensus and not cue["issues"]:
            rapid_lines = rapid_by_start.get(start)
            flags = structured_consensus_flags(
                cue["text"], rapid_lines, nocr_lines, iso
            )
            flags.extend(
                offline_anomaly_flags(cue["text"], lexicon=lexicon, lang=iso)
            )
            if flags:
                verified, review = verify_flagged_cue(
                    cue["text"],
                    flags,
                    image_png=image_png,
                    lexicon=lexicon,
                    reread=reread,
                    lang=iso,
                )
                if verified != cue["text"] and not validate_subtitle_text(
                    verified, lang=iso
                ):
                    cue["text"] = verified
                cue["review"] = review
                cue["issues"] = list(validate_subtitle_text(cue["text"], lang=iso))
        result = cue
    else:
        result = {"start": start, "end": end, "text": text, "issues": issues}
    if result["issues"]:
        raise RuntimeError(
            f"unresolved OCR validation issues for cue {start}-{end}: "
            + ", ".join(result["issues"])
        )
    return result


def _publish_srt_dir(srt_work_dir: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f".{destination.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        shutil.copytree(srt_work_dir, tmp)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"output already exists: {destination}")
        os.rename(tmp, destination)
    except BaseException:
        remove_path(tmp)
        raise


def _extract_vobsub_track(
    track_id: int,
    input_path: Path,
    idx_path: Path,
    sub_path: Path,
    config: Config,
    control: JobControl | None = None,
) -> None:
    """Extract a VobSub pair atomically; resume trusts only a completed marker."""
    marker = idx_path.with_suffix(".extracted")
    if idx_path.is_file() and sub_path.is_file() and marker.is_file():
        return
    remove_path(idx_path)
    remove_path(sub_path)
    remove_path(marker)
    tmp_idx = idx_path.with_name(f".{idx_path.stem}.{uuid.uuid4().hex[:8]}.idx")
    tmp_sub = tmp_idx.with_suffix(".sub")
    try:
        _run_tool(
            [
                config.mkvextract_bin,
                str(input_path),
                "tracks",
                f"{track_id}:{tmp_idx}",
            ],
            control,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if not (tmp_idx.is_file() and tmp_sub.is_file()):
            raise RuntimeError(
                f"mkvextract did not produce VobSub pair for track {track_id}"
            )
        os.replace(tmp_idx, idx_path)
        os.replace(tmp_sub, sub_path)
        write_text_atomic(marker, "ok\n")
    except BaseException:
        remove_path(tmp_idx)
        remove_path(tmp_sub)
        remove_path(idx_path)
        remove_path(sub_path)
        remove_path(marker)
        raise


class RunOutcome(str, Enum):
    COMPLETED = "completed"
    STOPPED = "stopped"


def _read_prompt(config: Config) -> str:
    return Path(config.prompt_file).read_text(encoding="utf-8").strip()


def run_conversion(
    job_id: str,
    parameters: dict,
    config: Config,
    control: JobControl,
    on_progress=None,
) -> RunOutcome:
    """Convert one job, checkpointing after every cue and stopping safely on request."""
    resolved: ResolvedJob = resolve_submission(parameters, config, check_existing=False)
    options = resolved.options
    work_dir = Path(config.state_dir) / "work" / job_id
    srt_work_dir = work_dir / "srts"
    work_dir.mkdir(parents=True, exist_ok=True)
    srt_work_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = _Checkpoint(
        Path(config.state_dir) / "checkpoints" / job_id / "checkpoint.json", job_id
    )
    checkpoint.save()
    prompt_tpl = _read_prompt(config)
    lexicon = load_offline_lexicon(config.offline_dictionary)
    previous_elapsed = float(checkpoint.data.get("elapsed_seconds", 0.0))
    started = time.monotonic()
    progress_state = {"total_units": 0}

    def elapsed() -> float:
        return previous_elapsed + max(0.0, time.monotonic() - started)

    def save_progress() -> None:
        checkpoint.data["elapsed_seconds"] = round(elapsed(), 3)
        checkpoint.save()
        total = progress_state["total_units"]
        done = checkpoint.completed_cues
        pct = min(99, int(done * 100 / total)) if total > 0 else 0
        eta = None
        if pct > 0 and total > done:
            eta = max(0, int(round(elapsed() * (total - done) / done)))
        elif pct > 0:
            eta = 0
        if on_progress is not None:
            on_progress(pct, eta)

    def stopped() -> bool:
        return control.stop_requested

    info = mkvmerge_json(resolved.input_path, config)
    selected = _select_tracks(info["tracks"], options)
    selected_ids = {t["id"] for t in selected}
    drop_ids = set(_non_western_drop_ids(info, options, selected_ids))
    if not selected and not drop_ids:
        raise RuntimeError("no matching VobSub subtitle tracks to convert")
    if stopped():
        save_progress()
        return RunOutcome.STOPPED

    slug = _slugify(resolved.input_path.stem)
    plans = []
    total_cues = 0
    for track in selected:
        if stopped():
            save_progress()
            return RunOutcome.STOPPED
        tid = track["id"]
        props = track["properties"]
        lang = props.get("language", "und") or "und"
        iso = _iso_code(lang)
        file_lang = _safe_filename_part(lang)
        idx_path = work_dir / f"{tid:02d}_{file_lang}.idx"
        sub_path = idx_path.with_suffix(".sub")
        if not (
            idx_path.is_file()
            and sub_path.is_file()
            and idx_path.with_suffix(".extracted").is_file()
        ):
            _log(f"[{slug}] extracting track {tid} ({lang}) ...")
            try:
                _extract_vobsub_track(
                    tid, resolved.input_path, idx_path, sub_path, config, control
                )
            except _StopConversion:
                save_progress()
                return RunOutcome.STOPPED
        _header, expected = _read_idx_entries(str(idx_path))
        plans.append(
            {
                "track": track,
                "tid": tid,
                "lang": lang,
                "file_lang": file_lang,
                "iso": iso,
                "idx_path": idx_path,
                "sub_path": sub_path,
                "expected": expected,
            }
        )
        total_cues += len(expected)
        if stopped():
            save_progress()
            return RunOutcome.STOPPED

    mux_units = 0 if options.no_mux else 1
    progress_state["total_units"] = total_cues + mux_units
    checkpoint.save()
    if on_progress is not None and total_cues > 0:
        on_progress(0, None)

    records = []
    server_stack = contextlib.ExitStack()
    model_started = False

    def ensure_model() -> None:
        nonlocal model_started
        if not model_started:
            server_stack.enter_context(
                _model_server(config, work_dir, options.workers, control)
            )
            model_started = True

    try:
        for plan in plans:
            if stopped():
                save_progress()
                return RunOutcome.STOPPED
            tid = plan["tid"]
            lang = plan["lang"]
            file_lang = plan["file_lang"]
            iso = plan["iso"]
            expected = plan["expected"]
            label = f"{slug}/{tid:02d}_{lang}"
            def reread_image(_png, _iso=iso, _lang=lang):
                return _ocr_image(
                    config.model_server_url,
                    _png,
                    REVIEW_PROMPT,
                    _iso,
                    _lang_name(_lang),
                    MODEL_NAME,
                )
            ts = checkpoint.track(tid, lang, iso)
            starts = [start for start, _pos in expected]
            nocr_lines = {int(k): v for k, v in ts["nocr"].items()}
            rapid_lines = {int(k): v for k, v in ts["rapid"].items()}

            if iso in LATIN_ITALIC_ISO and (
                not options.no_nocr_italics or not options.no_consensus
            ):
                if not ts["nocr_done"]:
                    nocr_map = _nocr_cues(
                        str(plan["idx_path"]), str(work_dir), config, control
                    )
                    matched = _match_nocr_lines(nocr_map, starts)
                    ts["nocr"] = {str(k): v for k, v in matched.items()}
                    ts["nocr_done"] = True
                    nocr_lines = matched
                    save_progress()
                    if stopped():
                        return RunOutcome.STOPPED
                if not ts["rapid_done"] and not options.no_consensus:
                    rapid_map = _rapidocr_cues(
                        str(plan["idx_path"]),
                        str(plan["sub_path"]),
                        str(work_dir),
                        config,
                        control,
                    )
                    matched = _match_nocr_lines(rapid_map, starts, tolerance=10)
                    ts["rapid"] = {str(k): v for k, v in matched.items()}
                    ts["rapid_done"] = True
                    rapid_lines = matched
                    save_progress()
                    if stopped():
                        return RunOutcome.STOPPED

            done = {int(k) for k in ts["cues"]}
            pending_indices = [i for i in range(len(expected)) if i not in done]
            srt_path = srt_work_dir / f"{tid:02d}_{file_lang}.srt"
            if pending_indices:
                images = _read_vobsub_images(
                    str(plan["idx_path"]), str(plan["sub_path"])
                )
                image_map, missing = _assign_images_to_entries(images, expected)
                pending_images = [
                    i for i in pending_indices if i in image_map
                ]
                pending_missing = [
                    i for i in pending_indices if i in missing
                ]
                if pending_images or pending_missing:
                    ensure_model()
                if pending_images:
                    _log(f"[{label}] OCR {len(pending_images)} cues ...")

                    def run_one(index: int) -> dict:
                        image = image_map[index]
                        return _ocr_image(
                            config.model_server_url,
                            image[2],
                            prompt_tpl,
                            iso,
                            _lang_name(lang),
                        )

                    executor = ThreadPoolExecutor(max_workers=options.workers)
                    inflight = {}
                    queue = iter(pending_images)
                    try:
                        while True:
                            if (
                                control.cancel_requested
                                or control.shutdown_requested
                            ):
                                break
                            if not (
                                control.pause_requested or control.suspend_requested
                            ):
                                while len(inflight) < options.workers:
                                    try:
                                        index = next(queue)
                                    except StopIteration:
                                        break
                                    inflight[executor.submit(run_one, index)] = index
                            if not inflight:
                                break
                            done_futs, _ = wait(
                                list(inflight),
                                timeout=0.1,
                                return_when=FIRST_COMPLETED,
                            )
                            for future in done_futs:
                                index = inflight.pop(future)
                                try:
                                    rec = future.result()
                                except Exception as exc:  # noqa: BLE001
                                    rec = {
                                        "text": "",
                                        "issues": ["request_error"],
                                        "error": str(exc),
                                    }
                                image = image_map[index]
                                exp_start = expected[index][0]
                                start, end = _align_times(
                                    image[0], image[1], exp_start, label
                                )
                                cue = _finalize_cue(
                                    start,
                                    end,
                                    rec["text"],
                                    rec["issues"],
                                    iso,
                                    options,
                                    nocr_lines,
                                    rapid_lines,
                                    image_png=image[2],
                                    lexicon=lexicon,
                                    reread=reread_image,
                                )
                                ts["cues"][str(index)] = cue
                                _write_srt(srt_path, _track_cues(ts))
                                save_progress()
                    finally:
                        if control.cancel_requested or control.shutdown_requested:
                            for future in inflight:
                                future.cancel()
                            executor.shutdown(wait=False, cancel_futures=True)
                        else:
                            executor.shutdown(wait=True)
                    if stopped():
                        save_progress()
                        return RunOutcome.STOPPED

                if pending_missing:
                    if stopped():
                        save_progress()
                        return RunOutcome.STOPPED
                    _log(
                        f"[{label}] recovering {len(pending_missing)} cues via seconv ..."
                    )
                    subset_dir = work_dir / f"subset_{uuid.uuid4().hex[:10]}"
                    subset_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        subset_idx = _write_idx_subset(
                            str(plan["idx_path"]),
                            pending_missing,
                            str(subset_dir),
                            f"{tid:02d}_{file_lang}",
                        )
                        extra = _recognize_seconv(
                            subset_idx,
                            config,
                            config.model_server_url,
                            str(config.prompt_file),
                            iso,
                            _lang_name(lang),
                            MODEL_NAME,
                            str(work_dir),
                            control,
                        )
                    finally:
                        remove_path(subset_dir)
                    extra.sort(key=lambda c: c["start"])
                    if len(extra) != len(pending_missing):
                        raise RuntimeError(
                            f"{label}: fallback returned {len(extra)} cues, "
                            f"expected {len(pending_missing)}"
                        )
                    for index, rec in zip(pending_missing, extra):
                        exp_start = expected[index][0]
                        start, end = _align_times(
                            rec["start"], rec["end"], exp_start, label
                        )
                        cue = _finalize_cue(
                            start,
                            end,
                            rec["text"],
                            rec["issues"],
                            iso,
                            options,
                            nocr_lines,
                            rapid_lines,
                            image_png=None,
                            lexicon=lexicon,
                            reread=None,
                        )
                        ts["cues"][str(index)] = cue
                        _write_srt(srt_path, _track_cues(ts))
                        save_progress()
                    if stopped():
                        save_progress()
                        return RunOutcome.STOPPED
                if stopped():
                    save_progress()
                    return RunOutcome.STOPPED
                if len(ts["cues"]) != len(expected):
                    raise RuntimeError(
                        f"{label}: completed {len(ts['cues'])}/{len(expected)} cues"
                    )
            review_flags = [
                flag
                for cue in ts["cues"].values()
                for flag in cue.get("review", [])
            ]
            if review_flags:
                resolved_count = sum(
                    1 for flag in review_flags if flag.get("resolved")
                )
                _log(
                    f"[{label}] verification: {len(review_flags)} flag(s), "
                    f"{resolved_count} resolved, "
                    f"{len(review_flags) - resolved_count} unresolved"
                )
            _write_srt(srt_path, _track_cues(ts))
            records.append({"track_id": tid, "lang": lang, "srt": str(srt_path)})
            if stopped():
                save_progress()
                return RunOutcome.STOPPED

        if stopped():
            save_progress()
            return RunOutcome.STOPPED

        published_srt = None
        try:
            if options.save_srts or options.no_mux:
                if stopped():
                    raise _StopConversion()
                _publish_srt_dir(srt_work_dir, resolved.srt_dir)
                published_srt = resolved.srt_dir
                if stopped():
                    raise _StopConversion()
            if not options.no_mux:
                mux_movie(
                    config,
                    slug,
                    resolved.input_path,
                    records,
                    resolved.output_path,
                    drop_ids=drop_ids,
                    control=control,
                )
        except BaseException:
            if published_srt is not None:
                remove_path(published_srt)
            raise
        return RunOutcome.COMPLETED
    except _StopConversion:
        save_progress()
        return RunOutcome.STOPPED
    finally:
        server_stack.close()
