"""Runtime locations and worker configuration.

Defaults match the repository layout for local development and the container layout:
the package lives in ``<root>/enhancia_subtitle_converter`` and downloaded/built runtime
artifacts live in ``<root>/tools``.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DEFAULT_PROMPT_FILE = PACKAGE_DIR / "prompts" / "vlm_subtitle.txt"


def _env_path(name: str, default: str | os.PathLike) -> Path:
    value = os.getenv(name)
    return Path(value) if value else Path(default)


def _default_tool(env_name: str, binary: str, repo_relative: str) -> Path:
    env = os.getenv(env_name)
    if env:
        return Path(env)
    found = shutil.which(binary)
    if found:
        return Path(found)
    return PROJECT_ROOT / "tools" / repo_relative


def _default_pgsrip() -> Path:
    env = os.getenv("PGSRIP_BIN")
    if env:
        return Path(env)
    found = shutil.which("pgsrip")
    if found:
        return Path(found)
    return PROJECT_ROOT / "tools/venv/bin/pgsrip"


@dataclass(frozen=True)
class Config:
    input_dir: Path = field(
        default_factory=lambda: _env_path("WORKER_INPUT_DIR", "/input")
    )
    output_dir: Path = field(
        default_factory=lambda: _env_path("WORKER_OUTPUT_DIR", "/output")
    )
    state_dir: Path = field(
        default_factory=lambda: _env_path("WORKER_STATE_DIR", "/state")
    )
    host: str = field(default_factory=lambda: os.getenv("WORKER_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("WORKER_PORT", "8080")))

    model_server_host: str = "127.0.0.1"
    model_server_port: int = field(
        default_factory=lambda: int(os.getenv("MODEL_SERVER_PORT", "18080"))
    )
    model_path: Path = field(
        default_factory=lambda: _env_path(
            "MODEL_PATH",
            PROJECT_ROOT / "tools/models/qwen3-vl-8b/Qwen3VL-8B-Instruct-Q8_0.gguf",
        )
    )
    mmproj_path: Path = field(
        default_factory=lambda: _env_path(
            "MMPROJ_PATH",
            PROJECT_ROOT
            / "tools/models/qwen3-vl-8b/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
        )
    )
    llama_server_bin: Path = field(
        default_factory=lambda: _default_tool(
            "LLAMA_SERVER_BIN", "llama-server", "llama.cpp/llama-server"
        )
    )
    seconv_bin: Path = field(
        default_factory=lambda: _default_tool("SECONV_BIN", "seconv", "seconv/seconv")
    )
    nocr_db: Path = field(
        default_factory=lambda: _env_path(
            "NOCR_DB", PROJECT_ROOT / "tools/ocr-db/Latin.nocr"
        )
    )
    latin_db: Path = field(
        default_factory=lambda: _env_path(
            "LATIN_DB", PROJECT_ROOT / "tools/ocr-db/Latin.db"
        )
    )
    rapidocr_dir: Path = field(
        default_factory=lambda: _env_path(
            "RAPIDOCR_DIR", PROJECT_ROOT / "tools/rapidocr-models"
        )
    )
    pgsrip_bin: Path = field(default_factory=_default_pgsrip)
    prompt_file: Path = field(
        default_factory=lambda: _env_path("PROMPT_FILE", DEFAULT_PROMPT_FILE)
    )
    offline_dictionary: Path = field(
        default_factory=lambda: _env_path(
            "OFFLINE_DICTIONARY", "/usr/share/dict/american-english"
        )
    )
    mkvmerge_bin: str = field(
        default_factory=lambda: os.getenv("MKVMERGE_BIN", "mkvmerge")
    )
    mkvextract_bin: str = field(
        default_factory=lambda: os.getenv("MKVEXTRACT_BIN", "mkvextract")
    )
    default_workers: int = field(
        default_factory=lambda: int(os.getenv("WORKER_DEFAULT_WORKERS", "8"))
    )

    @property
    def model_server_url(self) -> str:
        return f"http://{self.model_server_host}:{self.model_server_port}"


def ensure_runtime_dirs(config: Config) -> None:
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
