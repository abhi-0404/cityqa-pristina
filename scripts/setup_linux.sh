#!/usr/bin/env bash
# One-time setup on Ubuntu 22.04/24.04 with an NVIDIA GPU (organiser rerun: RTX 4090).
# Needs internet only for this step; the answering run itself is fully offline.
#   scripts/setup_linux.sh                (CUDA build; installs nvidia-cuda-toolkit if a GPU is there but nvcc is not;
#                                          stops with an error if that fails; CPU build when there is no GPU)
#   CITYQA_CPU=1 scripts/setup_linux.sh   (force the slow CPU build, e.g. when CUDA cannot be installed)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src DEBIAN_FRONTEND=noninteractive
log() { printf '\n== %s\n' "$*"; }

# 1. System packages: build tools, curl, and Tesseract for scanned pages (OCR is optional).
log "system packages"
if [ "$(id -u)" = 0 ]; then SUDO=""; elif command -v sudo >/dev/null && sudo -n true 2>/dev/null; then SUDO=sudo; else SUDO=none; fi
if [ "$SUDO" != none ]; then
  $SUDO apt-get update -qq || echo "WARNING: apt-get update failed (a broken apt source?); trying the install anyway"
  $SUDO apt-get install -y -qq build-essential cmake git curl ca-certificates \
    || echo "WARNING: build tools not installed"
  $SUDO apt-get install -y -qq tesseract-ocr tesseract-ocr-sqi tesseract-ocr-ukr tesseract-ocr-mkd \
    tesseract-ocr-srp tesseract-ocr-rus || echo "WARNING: Tesseract not installed; OCR stays off (scanned pages unread)"
else
  echo "WARNING: no root and no passwordless sudo; skipping apt. Needs build-essential cmake git curl (tesseract-ocr for OCR)."
fi

# 2. Python environment (uv), pinned by uv.lock.
log "python environment"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
command -v uv >/dev/null || { echo "ERROR: uv is not on PATH after install" >&2; exit 1; }
uv sync --frozen

# 3. llama.cpp server, pinned release tag, built static. CUDA when a GPU is present, CPU otherwise.
log "llama-server"
LLAMA_TAG="${LLAMA_TAG:-b13146}"
if [ ! -x bin/llama/llama-server ]; then
  for t in cmake git c++; do command -v "$t" >/dev/null || { echo "ERROR: $t missing (apt install build-essential cmake git)" >&2; exit 1; }; done
  CUDA=OFF
  if [ "${CITYQA_CPU:-0}" = 1 ]; then
    echo "WARNING: CITYQA_CPU=1, building llama-server for CPU only (slow: about 6-7 hours for 600 questions)"
  else
    have_nvcc() { command -v nvcc >/dev/null || export PATH="/usr/local/cuda/bin:$PATH"; command -v nvcc >/dev/null; }
    if have_nvcc; then CUDA=ON
    elif nvidia-smi >/dev/null 2>&1; then
      # NVIDIA driver present but no CUDA toolkit (stock Ubuntu): install it from apt, same way as step 1.
      echo "NVIDIA GPU found but nvcc is missing; installing nvidia-cuda-toolkit"
      if grep -qi microsoft /proc/version 2>/dev/null; then
        # WSL: Ubuntu's toolkit package can pull driver libraries that break WSL GPU access
        echo "WARNING: WSL detected; not installing nvidia-cuda-toolkit automatically (use NVIDIA's WSL CUDA toolkit)"
      elif [ "$SUDO" != none ]; then
        $SUDO apt-get install -y -qq nvidia-cuda-toolkit || echo "WARNING: nvidia-cuda-toolkit did not install"
      else
        echo "WARNING: no root and no passwordless sudo; cannot install nvidia-cuda-toolkit"
      fi
      if have_nvcc; then CUDA=ON; else
        echo "ERROR: an NVIDIA GPU is present but the CUDA toolkit (nvcc) is not available, so llama-server would be CPU only" >&2
        echo "       and about 6-7 hours slow. Install it (sudo apt-get install nvidia-cuda-toolkit) and rerun," >&2
        echo "       or accept the slow CPU build with: CITYQA_CPU=1 scripts/setup_linux.sh" >&2
        exit 1
      fi
    else
      echo "WARNING: no NVIDIA GPU found (nvidia-smi failed); building llama-server for CPU only (slow)"
    fi
  fi
  rm -rf bin/llama-src
  git clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp bin/llama-src
  # CUDA archs: 89 = RTX 40xx (the rerun GPU), 86 = RTX 30xx, 75 = T4/RTX 20xx. Override with CUDA_ARCHS.
  # CUDA older than 11.8 (Ubuntu 22.04 apt ships 11.5) cannot build sm_89; sm_86 code still runs on RTX 40xx.
  ARCHS="${CUDA_ARCHS:-75;86;89}"
  if [ "$CUDA" = ON ] && [ -z "${CUDA_ARCHS:-}" ]; then
    NVCC_VER=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1 \2/p')
    set -- $NVCC_VER
    if [ -n "${1:-}" ] && { [ "$1" -lt 11 ] || { [ "$1" -eq 11 ] && [ "${2:-0}" -lt 8 ]; }; }; then
      ARCHS="75;86"; echo "CUDA $1.$2 is older than 11.8: building for sm_75 and sm_86 only"
    fi
  fi
  cmake -S bin/llama-src -B bin/llama-src/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CUDA="$CUDA" -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" -DLLAMA_CURL=OFF \
    || { echo "ERROR: cmake could not configure llama.cpp (CUDA=$CUDA, archs $ARCHS). Set CUDA_ARCHS, or CITYQA_CPU=1 for a CPU build" >&2; exit 1; }
  cmake --build bin/llama-src/build --target llama-server -j "$(nproc)"
  mkdir -p bin/llama && cp bin/llama-src/build/bin/llama-server bin/llama/
  bin/llama/llama-server --version >/dev/null 2>&1 || { echo "ERROR: built llama-server does not run" >&2; exit 1; }
  echo "built llama-server (CUDA=$CUDA)"
fi

# 4. Model weights: the single generative model (Apache-2.0) and the embedding model.
log "models"
mkdir -p models/embed
MODEL="${CITYQA_MODEL:-models/Qwen3.5-2B-Q4_K_M.gguf}"
if ! uv run --frozen python scripts/check_model.py "$MODEL" >/dev/null 2>&1; then
  curl -fL --retry 3 -o "$MODEL.part" \
    "https://huggingface.co/bartowski/Qwen_Qwen3.5-2B-GGUF/resolve/main/Qwen_Qwen3.5-2B-Q4_K_M.gguf"
  mv "$MODEL.part" "$MODEL"
fi
uv run --frozen python scripts/check_model.py "$MODEL"
CITYQA_EMBED_CACHE=models/embed uv run --frozen python -c "
from fastembed import TextEmbedding
from cityqa.dense import MODEL_NAME, _cache_dir
m = TextEmbedding(model_name=MODEL_NAME, cache_dir=_cache_dir())
v = list(m.embed(['proof the encoder loads']))[0]
print('embedding model ready:', MODEL_NAME, len(v), 'dims')"

# 5. Offline self-check: the same load the answering run does, with the network off.
log "offline self-check"
HF_HUB_OFFLINE=1 uv run --frozen python -c "
from fastembed import TextEmbedding
from cityqa.dense import MODEL_NAME, _cache_dir
TextEmbedding(model_name=MODEL_NAME, cache_dir=_cache_dir()); print('offline load ok')"
echo "setup done"
