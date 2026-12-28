# AGENTS.md

Guidance for working in `enhancia-subtitle-converter`. Read `REQUIREMENTS.md` first — it is the
product contract. This file explains the repository and how to change it safely.

## Ground rules

- **Never modify a source MKV.** All conversion work reads under `/input` (or `input_dir`) and
  publishes new files under `/output` (or `output_dir`). Output publishing must be atomic and never
  overwrite an existing destination.
- **Keep the worker contract generic.** The HTTP API and job record shape in `REQUIREMENTS.md`
  (`id`, `parameters`, `state`, `progress.percent`, `progress.eta_seconds`, `error`, timestamps)
  must stay stable and worker-agnostic. Worker-specific settings belong only in submitted
  `parameters`.
- **State rules are strict.**
  - `/state/worker.db` is SQLite in WAL mode and the source of truth for jobs.
  - Checkpoint/work data lives only under `/state/checkpoints/<job-id>/` and
    `/state/work/<job-id>/`.
  - Completed, failed and cancelled jobs clean up their work/checkpoint files; paused, suspended
    and interrupted-running jobs keep them for resume.
  - `DELETE /jobs/{id}` deletes the record and state files, never `/output` files.
- **Job behavior rules.**
  - Exactly one job runs at a time, FIFO.
  - A paused job keeps the single slot; queued jobs wait. A suspended job releases the slot so
    queued work can run, and resume reacquires the slot (409 if it is busy).
  - Pause/suspend/cancel/shutdown are cooperative at cue boundaries via `JobControl`.
  - On pause, suspend, completion, failure, cancellation or idle queue, `llama-server` must be shut
    down (model GPU/RAM released) and per-job buffers released. `_model_server` is a context
    manager and must always exit.
  - On startup, interrupted `running` jobs resume from the checkpoint, `paused` stays paused,
    `suspended` stays suspended, and `queued` stays queued. `SIGTERM` checkpoints a running job and
    leaves it `running` for the next start.
- **Conversion behavior rules.**
  - Default Western-script conversion: only Latin/Greek VobSub tracks are converted; non-Western
    subtitle tracks are dropped from the output MKV unless `keep_non_western`; `all_languages`
    converts them too.
  - Preserve non-subtitle tracks and subtitle language/name/default/forced metadata.
  - Preserve bitmap orientation `0 = ink, 255 = background`; never infer inversion from pixel
    majority. Small cues get 2× nearest-neighbour upscaling.
  - Preserve the text cleanup/repair behavior in `text_cleanup.py` and the guards in
    `converter.py` (italic restoration, RapidOCR/nOCR consensus, fallback validation, Icelandic
    `þ`/`ð`, confusables, spacing). Do not weaken tests or fixtures to make a change pass.
  - In-progress SRTs/Llama logs stay under `/state/work/<job-id>/`; final outputs are written via
    atomic publish helpers in `utils.py` or `_publish_srt_dir` in `converter.py`.

## Repository map

| Area | Files |
| --- | --- |
| Product contract | `REQUIREMENTS.md` |
| User docs | `README.md` |
| Worker lifecycle / queue | `enhancia_subtitle_converter/jobs.py`, `control.py` |
| SQLite + paths/cleanup | `enhancia_subtitle_converter/store.py` |
| HTTP API | `enhancia_subtitle_converter/api.py` |
| CLI server + client | `enhancia_subtitle_converter/cli.py`, `__main__.py` |
| Config/env | `enhancia_subtitle_converter/config.py` |
| Submission validation | `enhancia_subtitle_converter/jobspec.py` |
| Conversion/OCR/checkpoints | `enhancia_subtitle_converter/converter.py` |
| Text cleanup stages | `enhancia_subtitle_converter/text_cleanup.py` |
| Filesystem/time helpers | `enhancia_subtitle_converter/utils.py` |
| Errors → HTTP codes | `enhancia_subtitle_converter/errors.py` |
| Tests + fixtures | `tests/`, `tests/fixtures/` |
| Container/CI | `Dockerfile`, `.dockerignore`, `.github/workflows/*.yml`, `requirements.txt` |

Runtime tools during local development are expected under ignored `tools/` (`tools/venv`,
`tools/models/qwen3-vl-8b`, `tools/llama.cpp`, `tools/seconv`, `tools/ocr-db`,
`tools/rapidocr-models`). Never commit
`tools/`, `out/`, `work/`, or `data/`; the Docker build downloads pinned artifacts instead.

## Commands

```bash
# Full test suite (stdlib unittest; no pytest dependency)
python3 -m unittest discover -s tests -t .

# With cv2/numpy/pgsrip available (bitmap and media tests enabled)
tools/venv/bin/python -m unittest discover -s tests -t .

# Run individual suites
python3 -m unittest tests.test_worker tests.test_store tests.test_jobspec
python3 -m unittest tests.test_api tests.test_cli tests.test_conversion_pipeline
python3 -m unittest tests.test_text_cleanup tests.test_converter tests.test_failure_regressions
python3 -m unittest tests.test_packaging

# Run the worker locally
python3 -m enhancia_subtitle_converter serve --host 127.0.0.1 --port 8080

# Build the container (needs Docker + enough disk for the CUDA base and ~9 GB model)
docker build -t enhancia-subtitle-converter .
```

## Testing conventions

- Use `unittest` (stdlib). Tests live in `tests/test_*.py`; shared helpers are in
  `tests/support.py` (temp config/paths, `FakeConverter`, `wait_until`).
- For worker/API tests, inject a fake converter into `JobManager` instead of starting a model;
  `FakeConverter` supports blocking, pause/suspend/cancel, failure, checkpoint markers and output
  writes.
- API tests start a real `ThreadingHTTPServer` on port `0` (`127.0.0.1`) and make HTTP requests
  with `urllib`; they do not mock the HTTP layer.
- Converter pipeline tests mock OCR/media/model boundaries (`mkvmerge_json`, `_read_vobsub_images`,
  `_ocr_image`, `_model_server`, `_run_tool`/`subprocess.run`) and assert checkpoint/publish behavior.
- Every real conversion failure should become a regression fixture under `tests/fixtures/` with a
  test in `tests/test_failure_regressions.py` (see `tests/fixtures/README.md`). Do not delete or
  loosen existing fixture cases.

## Change checklist

1. Read `REQUIREMENTS.md` sections relevant to the change.
2. Implement the smallest clean change; keep modules and dependencies logical (stdlib first —
   the HTTP API deliberately has no web framework dependency).
3. Add/update tests for new behavior and edge cases.
4. Run `python3 -m unittest discover -s tests -t .` (and full media tests if modifying converter
   image/bitmap paths).
5. If behavior or the worker contract changes, update `REQUIREMENTS.md` and `README.md` together.
6. Keep Docker/CI artifact versions pinned in `Dockerfile`/`requirements.txt`; no runtime downloads.
