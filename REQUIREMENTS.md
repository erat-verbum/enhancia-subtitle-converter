# enhancia-subtitle-converter — Requirements

`enhancia-subtitle-converter` is a Dockerized worker. Each job converts the bitmap subtitle tracks in
one source MKV to text and muxes a new MKV with text subtitle tracks. By default the new MKV is the
only output; SRT files are temporary working files unless requested. Callers control it over HTTP
(plus a thin CLI wrapper). It is an internal, single-GPU worker and **never modifies the source
MKV**.

## Worker behavior

- **One job at a time.** Jobs run strictly FIFO; new work waits as `queued`.
- **Job states:** `queued`, `running`, `paused`, `suspended`, `completed`, `failed`, `cancelled`.
- **Pause holds the slot.** A paused job keeps the worker busy; queued jobs wait until it is resumed
  or cancelled.
- **Suspend releases the slot.** `POST /jobs/{id}/suspend` stops a running job at the next safe cue
  boundary, saves completed-cue progress, releases the single worker slot, model server, GPU memory
  and RAM, and reports non-terminal state `suspended` while keeping checkpoints and work files.
  Queued work may run while a job is suspended. `POST /jobs/{id}/resume` continues the same job from
  its checkpoint and reacquires the slot; resuming while another job owns the slot returns `409`.
- **Cue-level checkpoints.** Pause and suspend stop at the next safe point and save completed-cue
  progress. On resume, at most the in-flight cue is repeated.
- **Restart resumes work.** Job records, queue order and checkpoints live in `/state`. After a
  restart, queued jobs stay queued, paused jobs stay paused, suspended jobs stay suspended, and an
  interrupted `running` job resumes from its last checkpoint automatically. Finished records are
  kept until deleted.
- **Cancel cleans up.** Cancelling a `queued` job marks it `cancelled` immediately. Cancelling a
  `running`, `paused` or `suspended` job stops it promptly, removes temporary files, checkpoints and
  partial outputs, then marks it `cancelled`.
- **Release memory when not running.** The model server and OCR workers run only while a job is
  actively converting. On pause, suspend, completion, failure, cancellation or an empty queue they
  shut down and per-job buffers are released, freeing GPU memory and RAM. Resume reloads the model
  lazily; reload time counts as part of the resumed run.
- **Safe output.** Final files are written atomically. A job never overwrites an existing file.

## State and persistence

SQLite is a good fit here: one embedded file, transactional updates, no extra service, and the
Python standard library already includes it.

- **Job database:** `/state/worker.db` is a SQLite database in WAL mode and the source of truth for
  job records: `parameters`, queue order, state, progress, timestamps and `error`. Every state
  change is a transaction, so API readers never see partial writes.
- **Checkpoints:** Large or frequently rewritten data stays out of SQLite. Per-job cue checkpoints
  are JSON files under `/state/checkpoints/<job-id>/`, replaced atomically after each completed cue;
  in-progress SRT files live under `/state/work/<job-id>/`.
- **Startup recovery:** The worker reads SQLite, keeps queued jobs queued, paused jobs paused and
  suspended jobs suspended, resumes interrupted `running` jobs from their checkpoint files, and
  removes orphaned temporary work from terminal jobs.
- **Cleanup:** Completing, failing or cancelling a job removes its checkpoint and work files.
  `DELETE /jobs/{id}` also removes its database row; neither ever touches files in `/output`.
- **Volume requirement:** `/state` must be a local persistent Docker volume (not a network
  filesystem), so SQLite locking and WAL are reliable.

## Worker control API

The API is shared by all enhancia workers: its job record contains only generic worker fields, while
worker-specific settings stay in the job submission. It listens on port `8080`, uses JSON, and
requires no authentication (internal network only).

| Method   | Path                   | Action                                                       |
| -------- | ---------------------- | ------------------------------------------------------------ |
| `GET`    | `/health`              | Return `200 {"status":"ok"}` when the worker is responsive.  |
| `POST`   | `/jobs`                | Submit a job; return `201` with the job record.              |
| `GET`    | `/jobs`                | List all job records.                                        |
| `GET`    | `/jobs/{id}`           | Return one job record.                                       |
| `POST`   | `/jobs/{id}/pause`     | Pause a `running` job; return its record when paused.        |
| `POST`   | `/jobs/{id}/suspend`   | Suspend a `running` job; return its record when suspended.   |
| `POST`   | `/jobs/{id}/resume`    | Resume a `paused` or `suspended` job; return its record.     |
| `POST`   | `/jobs/{id}/cancel`    | Cancel a `queued`, `running`, `paused` or `suspended` job; return record. |
| `DELETE` | `/jobs/{id}`           | Delete a finished/failed/cancelled record (not its outputs). |

Unknown job IDs return `404`. Invalid transitions (for example pausing a completed job or deleting
an active job) return `409`. Invalid payloads, options or paths return `400`.

### Job record

Every endpoint that returns a job returns the same worker-agnostic shape:

```json
{
  "id": "job_01J...",
  "parameters": {
    "input": "/input/Sherlock Holmes (2009).mkv",
    "output": "/output/Sherlock Holmes (2009) - Text Subs.mkv",
    "options": { "langs": ["eng", "spa"], "workers": 8 }
  },
  "state": "running",
  "progress": { "percent": 42, "eta_seconds": 95 },
  "error": null,
  "created_at": "2026-12-23T12:00:00Z",
  "started_at": "2026-12-23T12:00:03Z",
  "finished_at": null
}
```

| Field                  | Meaning                                                                             |
| ---------------------- | ----------------------------------------------------------------------------------- |
| `id`                   | Opaque unique job identifier.                                                       |
| `parameters`           | Exact submission JSON, persisted and returned unchanged so callers can recover the source MKV, destination and options. |
| `state`                | One of the seven states above.                                                      |
| `progress.percent`     | Overall completion, `0`–`100`. Never decreases; reaches `100` only on `completed`.  |
| `progress.eta_seconds` | Whole seconds remaining while running, or `null` when unknown (queued, paused, suspended, done). |
| `error`                | `null`, or a human-readable message when `state` is `failed`.                       |
| `created_at` / `started_at` / `finished_at` | RFC 3339 UTC timestamps; `null` if not reached.        |

### Submitting a job

```json
POST /jobs
{
  "input": "/input/Sherlock Holmes (2009).mkv",
  "output": "/output/Sherlock Holmes (2009) - Text Subs.mkv",
  "options": {
    "langs": ["eng", "spa"],
    "workers": 8
  }
}
```

- `input` (required): absolute path to an existing MKV under the read-only `/input` mount.
- `output` (optional): absolute path under `/output`, which must not already exist. Defaults to
  `/output/<input stem> - Text Subs.mkv`.
- By default SRTs are temporary and discarded once the job finishes. `save_srts` keeps them in
  `<output stem>_srts/`, for example `/output/Sherlock Holmes (2009) - Text Subs_srts/`. With
  `no_mux`, no MKV is created and SRTs are always saved there.
- `options` (optional): defaults are used when omitted. Unknown option keys are rejected, and any
  requested output path must not already exist.

| Option             | Default          | Meaning                                                               |
| ------------------ | ---------------- | --------------------------------------------------------------------- |
| `langs`            | all eligible     | Three-letter language codes to convert, e.g. `["eng","spa"]`.         |
| `tracks`           | all eligible     | Subtitle track IDs to convert.                                        |
| `all_languages`    | `false`          | Also convert non-Western VobSub tracks.                               |
| `keep_non_western` | `false`          | Leave non-Western subtitle tracks untouched in the output MKV.        |
| `save_srts`        | `false`          | Keep generated SRT files in `<output stem>_srts/`.                    |
| `no_mux`           | `false`          | Write SRT files only (always saved) and create no output MKV.         |
| `no_nocr_italics`  | `false`          | Disable nOCR italic restoration.                                      |
| `no_consensus`     | `false`          | Disable the RapidOCR/nOCR consensus repair pass.                      |
| `workers`          | `8`              | Parallel OCR requests; positive integer.                              |

Model, server, prompt and mount settings are container configuration, not job options.

A thin CLI in the image exposes the same operations over the local API — `submit`, `list`,
`status`, `pause`, `suspend`, `resume`, `cancel`, `delete` — and prints JSON.

## Conversion quality

- **Automatic by default.** A job with no options produces a correct result with no per-film config.
  Western-script VobSub tracks are converted; non-Western subtitle tracks are removed from the
  output MKV unless `keep_non_western` is set; `all_languages` converts them as well.
- **Track preservation.** All non-subtitle streams are kept. Converted tracks become SubRip text
  tracks with the same order, language and default/forced flags; original track names are kept, or
  language names are used when no name exists.
- **Accurate text.** OCR output preserves spelling, diacritics, punctuation and italics, with
  normalized line wrapping. Invalid output is rejected and retried, falling back to nOCR when
  needed. After the main OCR pass, a verification pass compares punctuation/casing across the
  secondary engines (flags only), runs offline anomaly checks for punctuation/case and
  dictionary-unknown lowercase words, and verifies flagged cues against the source bitmaps:
  punctuation is checked geometrically and ambiguous word/case flags get a focused re-read.
  Ambiguous flags are left unchanged and recorded on the cue as resolved/unresolved review
  metadata. Offline dictionary checks apply to English cues; other scripts still get the
  punctuation/case checks.
- **Safe automatic repairs.** Consensus spelling changes apply only when RapidOCR and nOCR agree
  and pass guards for diacritics, `I`/`l`, `O`/`0`, spacing, and Icelandic `þ`/`ð`. Ambiguous
  `þ`/`ð` lookalikes are never guessed. Punctuation changes require bitmap confirmation;
  casing changes require agreeing secondary engines; focused word re-reads are accepted only when
  the new token is in the offline lexicon and the rest of the cue is unchanged.
- **Bitmap orientation is fixed.** `0` is ink and `255` is background; dense crops are never
  inverted by pixel majority. Small cues are 2× nearest-neighbour upscaled before OCR.
- **Regression gate.** These test suites must pass before release:
  `tests/test_converter.py`, `tests/test_text_cleanup.py` and
  `tests/test_failure_regressions.py`. The last runs **5,170 real failure cues** across all nine
  films / 44 tracks; new production failures become fixtures under `tests/fixtures/`.

## Container and resources

- **Image:** `enhancia-subtitle-converter` contains the code, Python environment, `mkvmerge` /
  `mkvextract`, `seconv`, `llama.cpp` and the Qwen3-VL-8B Q8 model weights. It needs no network
  access at runtime. Build inputs follow the rules below.
- **GPU:** NVIDIA GPU required, with roughly **12 GB VRAM** for the default Q8 model. No CPU
  fallback. Model GPU memory and workflow RAM are held only while a job is actively running.
- **Mounts:** `/input` read-only for source MKVs; `/output` read-write for results; `/state`
  read-write local persistent volume for the SQLite database, checkpoints and work files.
- **Ports:** `8080` for the control API. The model server is loopback-only inside the container.
- **Lifecycle:** `SIGTERM` checkpoints the running job and exits cleanly. Docker health checks use
  `GET /health`, and the worker resumes persisted work on start.

## Build reproducibility and artifact availability

The image is built once and runs offline. Builds rely on official package managers and upstream
distribution channels, with versions pinned so a build can be repeated.

- **Official package managers.** Use an official base image (for example NVIDIA CUDA on Ubuntu),
  install OS tools including `mkvtoolnix` with `apt`, and install Python dependencies from PyPI with
  `pip` from a pinned requirements file. No manual checksum files are needed.
- **Upstream distributions.** Runtime inputs that are not in OS or Python package managers come
  directly from their official projects:
  - Qwen3-VL-8B Q8 GGUF + mmproj from the official Qwen Hugging Face repository at a pinned
    revision/commit.
  - The prebuilt `llama.cpp` CUDA release binary from the official `ggml-org/llama.cpp` repository
    at a pinned release tag and matching CUDA runtime series.
  - `seconv` and OCR data (`Latin.db`, `Latin.nocr`) from the official Subtitle Edit
    release/repository at a pinned version/commit.
  - The RapidOCR `PP-OCRv6_rec_medium.onnx` recognizer from the official RapidOCR
    release at a pinned tag.
- **Pinning.** Pin Python package versions, the base image version, and upstream repository
  tags/commits; OS packages come from the base image's official repositories. Never use `latest` or
  floating branches. No SHA-256 manifests, personal artifact mirrors or manual checksum checks are
  required.
- **Production subset only.** Only runtime-required assets are copied into the image; the extra
  experimental models under `tools/models/` are not included.
- **No runtime downloads.** The running container never fetches code, models or data.

## CI/CD and releases

GitHub Actions runs CI and publishes release images to GitHub Container Registry.

- **Continuous integration.** Every pull request and push runs the three test suites and builds the
  Docker image without pushing it. A failed test or build blocks release.
- **Release pipeline.** Publishing a GitHub release triggers a workflow that builds the image from
  the released commit, reruns the tests, and pushes it to
  `ghcr.io/<owner>/enhancia-subtitle-converter` with the release tag (for example `v1.2.3`) plus
  `latest` for stable releases. It uses the workflow's built-in `GITHUB_TOKEN` with
  `packages: write`; no personal access token is stored.
- **Platform and runner.** Images are `linux/amd64` for NVIDIA GPUs. Building needs no GPU, but the
  runner needs enough disk for the CUDA base image, the ~9 GB baked model and image layers; use a
  larger GitHub runner or self-hosted builder if the standard runner is too small.
- **Release notes.** Each release names the published image reference and version.

## Non-goals

- Parallel job execution; a paused job holds the single worker slot.
- Upload/download of media through HTTP; files move through mounted volumes.
- Authentication, TLS or multi-tenancy.
- Editing or transcoding source video/audio.
- CPU-only execution.
