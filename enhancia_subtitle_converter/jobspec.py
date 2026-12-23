"""Validation and resolution of job submissions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .errors import ValidationError

_ALLOWED_TOP_LEVEL = {"input", "output", "options"}
_OPTION_KEYS = {
    "langs",
    "tracks",
    "all_languages",
    "keep_non_western",
    "save_srts",
    "no_mux",
    "no_nocr_italics",
    "no_consensus",
    "workers",
}
_BOOL_OPTIONS = {
    "all_languages",
    "keep_non_western",
    "save_srts",
    "no_mux",
    "no_nocr_italics",
    "no_consensus",
}


@dataclass(frozen=True)
class JobOptions:
    langs: tuple[str, ...] | None = None
    tracks: tuple[int, ...] | None = None
    all_languages: bool = False
    keep_non_western: bool = False
    save_srts: bool = False
    no_mux: bool = False
    no_nocr_italics: bool = False
    no_consensus: bool = False
    workers: int = 8


@dataclass(frozen=True)
class ResolvedJob:
    parameters: dict
    input_path: Path
    output_path: Path
    options: JobOptions

    @property
    def srt_dir(self) -> Path:
        return self.output_path.with_name(self.output_path.stem + "_srts")


def _absolute_path(value, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{label} must be a non-empty absolute path")
    p = Path(value)
    if not p.is_absolute():
        raise ValidationError(f"{label} must be an absolute path")
    return p


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _validate_options(raw) -> JobOptions:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValidationError("options must be an object")
    unknown = set(raw) - _OPTION_KEYS
    if unknown:
        raise ValidationError(f"unknown option(s): {', '.join(sorted(unknown))}")
    for key in _BOOL_OPTIONS:
        if key in raw and not isinstance(raw[key], bool):
            raise ValidationError(f"option {key} must be a boolean")

    langs = None
    if "langs" in raw:
        if not isinstance(raw["langs"], list) or not all(
            isinstance(x, str) and x.strip() for x in raw["langs"]
        ):
            raise ValidationError("option langs must be an array of language codes")
        langs = tuple(x.strip().lower() for x in raw["langs"])

    tracks = None
    if "tracks" in raw:
        if not isinstance(raw["tracks"], list) or not all(
            isinstance(x, int) and not isinstance(x, bool) and x > 0
            for x in raw["tracks"]
        ):
            raise ValidationError("option tracks must be an array of positive integers")
        tracks = tuple(raw["tracks"])

    workers = 8
    if "workers" in raw:
        value = raw["workers"]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValidationError("option workers must be a positive integer")
        workers = value

    return JobOptions(
        langs=langs,
        tracks=tracks,
        all_languages=bool(raw.get("all_languages", False)),
        keep_non_western=bool(raw.get("keep_non_western", False)),
        save_srts=bool(raw.get("save_srts", False)),
        no_mux=bool(raw.get("no_mux", False)),
        no_nocr_italics=bool(raw.get("no_nocr_italics", False)),
        no_consensus=bool(raw.get("no_consensus", False)),
        workers=workers,
    )


def resolve_submission(
    parameters: dict, config: Config, *, check_existing: bool = True
) -> ResolvedJob:
    if not isinstance(parameters, dict):
        raise ValidationError("job parameters must be an object")
    unknown = set(parameters) - _ALLOWED_TOP_LEVEL
    if unknown:
        raise ValidationError(
            f"unknown field(s): {', '.join(sorted(unknown))}"
        )
    if "input" not in parameters:
        raise ValidationError("input is required")

    input_raw = _absolute_path(parameters["input"], "input")
    input_root = Path(config.input_dir).resolve()
    input_path = input_raw.resolve()
    if not _within(input_path, input_root):
        raise ValidationError(f"input must be under {input_root}")
    if not input_path.is_file():
        raise ValidationError(f"input file not found: {input_raw}")
    if input_path.suffix.lower() != ".mkv":
        raise ValidationError("input must be an .mkv file")

    options = _validate_options(parameters.get("options"))
    if "workers" not in (parameters.get("options") or {}):
        options = JobOptions(
            langs=options.langs,
            tracks=options.tracks,
            all_languages=options.all_languages,
            keep_non_western=options.keep_non_western,
            save_srts=options.save_srts,
            no_mux=options.no_mux,
            no_nocr_italics=options.no_nocr_italics,
            no_consensus=options.no_consensus,
            workers=max(1, int(config.default_workers)),
        )

    output_root = Path(config.output_dir).resolve()
    if "output" in parameters:
        output_raw = _absolute_path(parameters["output"], "output")
        output_path = output_raw.resolve()
    else:
        output_path = (output_root / f"{input_path.stem} - Text Subs.mkv").resolve()
    if not _within(output_path, output_root) or output_path == output_root:
        raise ValidationError(f"output must be under {output_root}")

    resolved = ResolvedJob(
        parameters=parameters,
        input_path=input_path,
        output_path=output_path,
        options=options,
    )
    if check_existing:
        if not options.no_mux and output_path.exists():
            raise ValidationError(f"output already exists: {output_path}")
        if (options.no_mux or options.save_srts) and resolved.srt_dir.exists():
            raise ValidationError(f"output already exists: {resolved.srt_dir}")
    return resolved
