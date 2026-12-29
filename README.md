# enhancia-subtitle-converter

Dockerized single-GPU worker that converts bitmap VobSub subtitle tracks in an MKV to text and
muxes a new MKV with text subtitle tracks. It runs one job at a time, supports
pause/suspend/resume/cancel, persists jobs and cue checkpoints in `/state`, and never modifies the
source MKV.

- Product requirements: [`REQUIREMENTS.md`](REQUIREMENTS.md)
- Contributor / agent guide: [`AGENTS.md`](AGENTS.md)
- License: [`MIT`](LICENSE)

## Run the worker

```bash
docker build -t enhancia-subtitle-converter .
docker run --gpus all --stop-timeout 60 -p 8080:8080 \
  -v /path/to/movies:/input:ro \
  -v /path/to/results:/output \
  -v subtitle-state:/state \
  enhancia-subtitle-converter
```

`--stop-timeout 60` gives `SIGTERM` time to finish the in-flight cue and checkpoint before Docker
sends `SIGKILL` (Docker's default grace period is 10 seconds).

The image contains the Qwen3-VL-8B Q8 model, `llama.cpp` (CUDA), Subtitle Edit `seconv`, OCR data,
`mkvtoolnix`, and Python dependencies. It needs no network access at runtime. The NVIDIA GPU needs
roughly 12 GB VRAM; model memory is released whenever no job is actively converting.

Defaults: API on `0.0.0.0:8080`; inputs under `/input` (read-only); outputs under `/output`;
SQLite database, checkpoints and work files under `/state`.

## Control API

```bash
curl http://localhost:8080/health

curl -X POST http://localhost:8080/jobs \
  -H 'Content-Type: application/json' \
  -d '{"input":"/input/Sherlock Holmes (2009).mkv"}'

curl http://localhost:8080/jobs
curl http://localhost:8080/jobs/<job-id>
curl -X POST http://localhost:8080/jobs/<job-id>/pause
curl -X POST http://localhost:8080/jobs/<job-id>/suspend
curl -X POST http://localhost:8080/jobs/<job-id>/resume
curl -X POST http://localhost:8080/jobs/<job-id>/cancel
curl -X DELETE http://localhost:8080/jobs/<job-id>
```

By default a job writes only `<output stem>.mkv` (or
`/output/<input stem> - Text Subs.mkv`). SRT files are temporary unless `save_srts` is true, or
`no_mux` is true (SRT-only job). Unknown job IDs return `404`, invalid state operations return
`409`, and malformed payloads/options/paths return `400`. See `REQUIREMENTS.md` for the full job
record, options and error semantics.

## CLI

The image ships `enhancia-subtitle-converter`, a thin JSON client for the local API:

```bash
enhancia-subtitle-converter --url http://127.0.0.1:8080 submit \
  "/input/movie.mkv" --langs eng,spa --workers 8
enhancia-subtitle-converter list
enhancia-subtitle-converter status <job-id>
enhancia-subtitle-converter pause <job-id>
enhancia-subtitle-converter suspend <job-id>
enhancia-subtitle-converter resume <job-id>
enhancia-subtitle-converter cancel <job-id>
enhancia-subtitle-converter delete <job-id>
```

`python -m enhancia_subtitle_converter serve` starts the worker and API (the container default).

### Configuration

The container defaults match the mounted layout above. Options can be overridden with environment
variables:

| Variable | Default |
| --- | --- |
| `WORKER_HOST`, `WORKER_PORT` | `0.0.0.0`, `8080` |
| `WORKER_INPUT_DIR`, `WORKER_OUTPUT_DIR`, `WORKER_STATE_DIR` | `/input`, `/output`, `/state` |
| `WORKER_DEFAULT_WORKERS` | `8` (default for `options.workers`) |
| `WORKER_URL` | `http://127.0.0.1:8080` (CLI API base URL) |
| `MODEL_SERVER_PORT` | `18080` (loopback only) |
| `LLAMA_SERVER_BIN`, `SECONV_BIN`, `PGSRIP_BIN` | tool paths under `tools/` |
| `MODEL_PATH`, `MMPROJ_PATH` | Qwen GGUF paths under `tools/models/qwen3-vl-8b/` |
| `NOCR_DB`, `LATIN_DB`, `RAPIDOCR_DIR` | OCR data/model paths under `tools/` |
| `PROMPT_FILE`, `MKVMERGE_BIN`, `MKVEXTRACT_BIN` | package prompt, `mkvmerge`, `mkvextract` |
| `OFFLINE_DICTIONARY` | `/usr/share/dict/american-english` (word list for offline anomaly flags) |

The image downloads the official prebuilt `llama.cpp` CUDA binary for the pinned release tag and
matching CUDA runtime series, so `docker build` does not compile `llama.cpp`.

## Development

Run tests from the repository root:

```bash
python3 -m unittest discover -s tests -t .
```

Some tests need `cv2`/`numpy`/`pgsrip` for bitmap cases and are skipped when those packages are not
installed. The local development venv (`tools/venv/bin/python`) has the full media stack:

```bash
tools/venv/bin/python -m unittest discover -s tests -t .
```

Test coverage includes:

- text cleanup, model adapters, validation and formatting (`tests/test_text_cleanup.py`)
- italic restoration, consensus repair and fallback helpers (`tests/test_converter.py`)
- structured punctuation/case consensus, offline anomaly flags, bitmap punctuation
  verification and focused re-reads (`tests/test_verification.py`)
- 5,170 harvested real failure cues — 5,166 text cases plus four dense-crop bitmaps — and
  additional bitmap/VobSub fixtures (`tests/test_failure_regressions.py`, fixtures in
  `tests/fixtures/`)
- submission validation and track selection (`tests/test_jobspec.py`)
- SQLite store and orphan cleanup (`tests/test_store.py`)
- FIFO worker, pause/suspend/resume/cancel, shutdown recovery and restart resume (`tests/test_worker.py`)
- HTTP API and CLI contract (`tests/test_api.py`, `tests/test_cli.py`)
- resumable cue checkpoints, atomic mux publishing and SRT publishing
  (`tests/test_conversion_pipeline.py`)
- packaging and container build invariants (`tests/test_packaging.py`)

## Layout

```
enhancia_subtitle_converter/
  api.py          HTTP control API (stdlib ThreadingHTTPServer)
  cli.py          worker server and thin CLI client
  config.py       environment/container paths
  control.py      cooperative pause/suspend/cancel/shutdown flags
  converter.py    OCR pipeline, text repairs, muxing, cue checkpoints
  jobs.py         single-worker FIFO job manager and recovery
  jobspec.py      job payload/path/option validation
  store.py        SQLite WAL job store, workspace/checkpoint paths
  text_cleanup.py cleanup, formatting and validation stages
  verification.py punctuation/case consensus, anomaly flags, bitmap checks
tests/            unittest suites and regression fixtures
Dockerfile        Runtime image with prebuilt llama.cpp + pinned assets
.github/workflows/  CI tests/build and release image publishing to GHCR
```

## License

MIT

## Build and releases

`Dockerfile` downloads the official prebuilt `llama.cpp` CUDA release binary for a pinned tag plus
the pinned Qwen GGUF, `seconv` release and OCR data directly from their official upstreams. CI runs
tests and a non-pushing Docker build on pull requests and pushes. Publishing a GitHub Release runs
tests and pushes `ghcr.io/<owner>/enhancia-subtitle-converter:<release-tag>` (plus `latest` for
stable releases).
