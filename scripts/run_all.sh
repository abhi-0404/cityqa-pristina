#!/usr/bin/env bash
# Answer every Test question and write a validated submission. Offline.
#   scripts/run_all.sh [data_dir] [out.md]
# Fails loudly (non-zero exit) when the model is over the size limit, when llama-server never
# becomes healthy, or when the multilingual encoder cannot load (set CITYQA_NO_DENSE=1 to accept BM25 only).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${1:-data/raw}"
OUT="${2:-submissions/submission.md}"
MODEL="${CITYQA_MODEL:-models/Qwen3.5-2B-Q4_K_M.gguf}"
WORKERS="${CITYQA_WORKERS:-4}"
PORT="${CITYQA_PORT:-8080}"
export CITYQA_LLM_URL="http://127.0.0.1:$PORT"   # the client follows the server port
export PYTHONPATH=src HF_HUB_OFFLINE=1 PATH="$HOME/.local/bin:$PATH"

[ -f "$DATA/Test.csv" ] || { echo "ERROR: $DATA/Test.csv not found" >&2; exit 1; }
[ -x bin/llama/llama-server ] || { echo "ERROR: bin/llama/llama-server missing; run scripts/setup_linux.sh" >&2; exit 1; }
uv run --frozen python scripts/check_model.py "$MODEL"
if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "ERROR: port $PORT is already in use (another llama-server?); stop it or set CITYQA_PORT" >&2
  exit 1
fi

bin/llama/llama-server -m "$MODEL" --host 127.0.0.1 --port "$PORT" -c $((4096 * WORKERS)) -np "$WORKERS" \
  -ngl 99 -fa on --jinja --seed 7 --no-webui > logs_server.txt 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
healthy=0
for _ in $(seq 1 300); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then healthy=1; break; fi
  kill -0 "$SERVER" 2>/dev/null || break
  sleep 1
done
if [ "$healthy" != 1 ]; then
  echo "ERROR: llama-server did not become healthy; last lines of logs_server.txt:" >&2
  tail -n 30 logs_server.txt >&2
  exit 1
fi
grep -qiE "offloaded [1-9][0-9]*/[0-9]+ layers to GPU" logs_server.txt \
  || { echo "WARNING: no layers offloaded to GPU (CPU build or no CUDA device); the run will be slow"
       export CITYQA_LLM_TIMEOUT="${CITYQA_LLM_TIMEOUT:-600}"; }

DENSE=--require-dense
[ "${CITYQA_NO_DENSE:-0}" = 1 ] && DENSE=--no-dense
uv run --frozen python -m cityqa.run --data "$DATA" --questions "$DATA/Test.csv" --out "$OUT" \
  --workers "$WORKERS" --resume $DENSE
