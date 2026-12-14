# cityqa: tool-routed question answering over city documents

**The Pristina route-review demo uses synthetic data only. See [demo/pristina/README.md](demo/pristina/README.md).**

Entry for the Zindi **GenAI for Good Challenge: Cities Edition (Phase 1)** (IEEE HT x UNDP).
Licence: Apache-2.0 (see LICENSE and NOTICE). Third-party models keep their own licences (both Apache-2.0). PDF handling uses only permissive libraries (pypdfium2 Apache-2.0/BSD-3, pdfplumber and pdfminer.six MIT); the copyleft PyMuPDF is not used.

## What it does
Answers questions about municipal sources (PDF reports, scans, spreadsheets, registers,
GeoJSON layers, CityJSON 3D buildings) in English, Albanian, Ukrainian and Macedonian, and
writes the Markdown submission with an `### Evidence` list (`SOURCE_ID | locator | claim`) for
every answer.

Design principle: **the small model never does arithmetic and never writes evidence.**

| Step | How | Generative? |
|---|---|---|
| Ingest | pypdfium2 (PDF text, Apache-2.0/BSD) and pdfplumber (ruled tables, MIT), openpyxl/pandas (cell addresses), GeoJSON/CityJSON streaming readers, optional Tesseract OCR | no |
| Retrieve | Per-source BM25 (word + char 4-gram) fused with multilingual dense retrieval (paraphrase-multilingual-MiniLM-L12-v2, ONNX) | no |
| Route | Rules on the question and the source types: table / text-calculation / text | no |
| Table route | Model writes a JSON query spec under a per-table grammar (column and function enums); pandas computes | 1-2 calls |
| Compose (two sources) | "Using X from A and Y from B, ...": each part answered by the table route or one verified value copied from a passage; rules pick the operation; Python computes with unit conversion; declines when a unit or operand cannot be checked | 2-4 calls |
| Text calculation | Rules pick the operation (share, % change, difference, ratio); model copies the two operands; operands are verified against the cited passage; Python computes | 1 call |
| Text route | Model extracts an English answer + passage ids under a JSON grammar, or says "not found" | 1 call |
| Evidence | Built by code from chunk metadata (page, cell range, feature id) | no |
| Abstention | Cites the passages checked | no |

**The one generative model:** Qwen3.5-2B (Apache-2.0), GGUF Q4_K_M, served by llama.cpp.
**Budget:** at most 8 calls and 6,000 generated tokens per question (the hard limits of 15 calls and 12,000 tokens are enforced in code), with every call logged to `logs/calls.jsonl`.
Typical use is 1-2 calls and under 200 tokens per question.

## Reproduce (Ubuntu 22.04/24.04 + NVIDIA GPU)
Put the competition files (Test.csv, SampleSubmission.md, SourceManifest.csv, the SourceMaterials zip) in `data/raw`, then:
```bash
scripts/setup_linux.sh                  # once, needs internet: uv env, llama.cpp (CUDA build, installs nvidia-cuda-toolkit if a GPU has no nvcc; CITYQA_CPU=1 forces the slow CPU build), Tesseract, model weights
scripts/run_all.sh data/raw submissions/submission.md   # offline; ends with "VALID" when the file passes all checks
```
Windows (dev): `powershell -File scripts\run_local.ps1 -Data data\raw -Out submissions\sub.md`

| | |
|---|---|
| Hardware | Any NVIDIA GPU with 4 GB+ VRAM (model 1.4 GB + KV cache); CPU-only works, slower |
| RAM / disk | 8 GB RAM; about 3 GB disk (model, embedder, llama.cpp build) plus the extracted sources |
| Measured runtime | 30 questions, 9 sources: 5 min on an RTX 3050 Laptop (4 GB), 1 worker, including the one-off 69 s dense index build. A 4090 with 4 workers (`CITYQA_WORKERS=4`, the default in run_all.sh) should be several times faster: not measured. |
| Resume | `run_all.sh` resumes from `data/work/answers_Test.jsonl` after an interruption; rerunning is safe |
| Logs | `logs/calls.jsonl` (every model call: purpose, token counts, timing), `logs/answers.jsonl`, `logs/errors.log`, `logs_server.txt` |

The run ends with a budget report, for example:
```
routes: table=17, text=10, compose=2, table>text=1
fallbacks: 0, abstentions: 3 (10.0%), errors isolated: 0
budget per question: calls max 2 mean 1.1 (limit 15), generated tokens max 114 mean 77 (limit 12000)
```

Exit codes (each with a message on stderr): 1 = Test.csv / llama-server missing or server never healthy,
2 = SampleSubmission.md layout not understood, 3 = multilingual encoder missing (or set `CITYQA_NO_DENSE=1`),
4 = model file unreadable or over the 3.2B-parameter limit (`scripts/check_model.py` reads the GGUF header).

## Layout
```
src/cityqa/   ingest, frames, retrieval, dense, ocr, llm (budget guard), pipeline, submission, run, numbers, tools/
tests/        unit + end-to-end tests (pytest), synthetic fixtures, eval_train.py (local proxy scorer), audit-log.md
scripts/      serve.ps1, run_local.ps1, run_all.sh, setup_linux.sh, smoke_llm.py
docs/         pitch/ (narrative, pitch outline, Zindi write-up), proof/ (run logs), screenshots/ (Pristina demo)
```

## Data and rules compliance
- Only the provided sources are used. Test questions and sources are used at inference only: no training, no hard-coded answers, no ID lookups.
- Train.csv, Test.csv and other competition files are never indexed (tested).
- Non-generative tools only, besides the single model.
