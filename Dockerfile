# syntax=docker/dockerfile:1.7

ARG CUDA_VERSION=13.5.0
ARG UBUNTU_VERSION=24.04

# ---------------------------------------------------------------------------
# Build llama.cpp with CUDA support from a pinned upstream tag.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS llama-builder

ARG LLAMA_CPP_TAG=b13580
ARG LLAMA_BUILD_JOBS=2
ARG LLAMA_CUDA_ARCHITECTURES="75-virtual;80-virtual;86-real;89-real;90-virtual"
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        cmake \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch "${LLAMA_CPP_TAG}" \
        https://github.com/ggml-org/llama.cpp.git /src/llama.cpp

RUN cmake -S /src/llama.cpp -B /src/llama.cpp/build \
        -DGGML_CUDA=ON \
        -DGGML_NATIVE=OFF \
        -DCMAKE_CUDA_ARCHITECTURES="${LLAMA_CUDA_ARCHITECTURES}" \
        -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,/usr/local/cuda/compat" \
        -DLLAMA_CURL=OFF \
        -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /src/llama.cpp/build --target llama-server -j"${LLAMA_BUILD_JOBS}" \
    && mkdir -p /opt/llama \
    && cp -a /src/llama.cpp/build/bin/* /opt/llama/

# ---------------------------------------------------------------------------
# Runtime image: worker, Python dependencies, model and OCR tools.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}

ARG MODEL_REPO=Qwen/Qwen3-VL-8B-Instruct-GGUF
ARG MODEL_REVISION=f982a07559d4a2f6c8744d840bf6fccab30eea96
ARG SECONV_TAG=v5.5.0
ARG SECONV_ASSET=SeConv-Linux-x64.tar.gz
ARG RAPIDOCR_MODEL_TAG=v3.10.0

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app \
    WORKER_INPUT_DIR=/input \
    WORKER_OUTPUT_DIR=/output \
    WORKER_STATE_DIR=/state

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        python3 \
        python3-pip \
        python3-venv \
        mkvtoolnix \
        libfontconfig1 \
        libicu74 \
        libssl3t64 \
        zlib1g \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv

WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
# Install only the pinned closure to avoid pgsrip pulling GUI opencv-python
# alongside the pinned headless OpenCV build.
RUN pip install --no-cache-dir --no-deps -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

COPY enhancia_subtitle_converter /app/enhancia_subtitle_converter
COPY --from=llama-builder /opt/llama /app/tools/llama.cpp

RUN printf '#!/bin/sh\nexec python -m enhancia_subtitle_converter "$@"\n' \
        > /usr/local/bin/enhancia-subtitle-converter \
    && chmod +x /usr/local/bin/enhancia-subtitle-converter \
    && echo /app/tools/llama.cpp > /etc/ld.so.conf.d/llama.conf \
    && ldconfig

RUN mkdir -p \
        /app/tools/models/qwen3-vl-8b \
        /app/tools/seconv \
        /app/tools/ocr-db \
        /app/tools/rapidocr-models \
        /input /output /state \
    && curl -fsSL \
        "https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REVISION}/Qwen3VL-8B-Instruct-Q8_0.gguf" \
        -o /app/tools/models/qwen3-vl-8b/Qwen3VL-8B-Instruct-Q8_0.gguf \
    && curl -fsSL \
        "https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REVISION}/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf" \
        -o /app/tools/models/qwen3-vl-8b/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf \
    && curl -fsSL \
        "https://github.com/SubtitleEdit/subtitleedit/releases/download/${SECONV_TAG}/${SECONV_ASSET}" \
        -o /tmp/seconv.tar.gz \
    && tar -xzf /tmp/seconv.tar.gz -C /app/tools/seconv \
    && rm /tmp/seconv.tar.gz \
    && curl -fsSL \
        "https://raw.githubusercontent.com/SubtitleEdit/subtitleedit/${SECONV_TAG}/Ocr/Latin.db" \
        -o /app/tools/ocr-db/Latin.db \
    && curl -fsSL \
        "https://raw.githubusercontent.com/SubtitleEdit/subtitleedit/${SECONV_TAG}/Ocr/Latin.nocr" \
        -o /app/tools/ocr-db/Latin.nocr \
    && curl -fsSL \
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/${RAPIDOCR_MODEL_TAG}/onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx" \
        -o /app/tools/rapidocr-models/PP-OCRv6_rec_medium.onnx \
    && chmod +x /app/tools/llama.cpp/llama-server /app/tools/seconv/seconv

RUN /opt/venv/bin/python -c "import ctypes; import cv2, numpy, pgsrip, rapidocr; from enhancia_subtitle_converter.config import Config; c = Config(); required = [c.model_path, c.mmproj_path, c.llama_server_bin, c.seconv_bin, c.nocr_db, c.latin_db, c.pgsrip_bin, c.prompt_file]; assert all(p.is_file() for p in required), required; assert c.rapidocr_dir.is_dir() and list(c.rapidocr_dir.glob('*.onnx')), c.rapidocr_dir; ctypes.CDLL(str(c.seconv_bin.parent / 'libSkiaSharp.so')); ctypes.CDLL(str(c.seconv_bin.parent / 'libHarfBuzzSharp.so'))"

VOLUME ["/state"]
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2).read()"

CMD ["python", "-m", "enhancia_subtitle_converter", "serve"]
