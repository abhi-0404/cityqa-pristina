# cityqa: solution write-up for the Zindi technical assessment

GenAI for Good Challenge: Cities Edition, Phase 1 technical assessment (IEEE HT x UNDP, on Zindi).
Code licence: Apache-2.0 (LICENSE, NOTICE). Team: Abhishek Kumar, Pritam Kumar.

**Purpose.** The top teams hand over their code within 24 hours and the organisers rerun it on Ubuntu 24.04 with one RTX 4090 and no internet, on fresh cases. This file is a short solution description to go with that code.

---

## 1. Approach in one paragraph

A small model is unreliable at arithmetic and at writing citations, so cityqa never lets it do either. Each
question is routed by rules to one of four paths (table, text calculation, two-source compose, text). On the table
path the model only writes a small JSON query restricted to the table's real column names, and pandas computes the
answer. On the text paths the model copies a value and the passage it came from; operands are checked against that
passage and Python does the maths, with unit conversion. The `### Evidence` bullets are built by code from the
location metadata of each chunk (page, sheet and cell range, feature id). When nothing checkable is found, the
answer says the information is insufficient and cites what was checked.

## 2. Pipeline

| Step | How | Model calls |
|---|---|---|
| Ingest | pypdfium2 (PDF text) and pdfplumber (ruled tables), openpyxl and pandas (cell addresses), streaming GeoJSON and CityJSON readers, optional Tesseract OCR for scans. Encoding detection, zip members extracted one by one | 0 |
| Retrieve | Per-source BM25 (words and character 4-grams) fused with multilingual dense retrieval (paraphrase-multilingual-MiniLM-L12-v2, ONNX, via fastembed) | 0 |
| Route | Rules on the question and the source types | 0 |
| Table route | Model writes a JSON query spec under a per-table grammar (column and function enums); pandas computes | 1-2 |
| Compose (two sources) | Each part answered by the table route or one verified value from a passage; rules pick the operation; Python computes with unit conversion; declines when a unit or operand cannot be checked | 2-4 |
| Text calculation | Rules pick the operation (share, percent change, difference, ratio); model copies the two operands; operands verified against the passage; Python computes | 1 |
| Text route | Model extracts the answer and passage ids under a JSON grammar, or says "not found" | 1 |
| Evidence | Built by code from chunk metadata: `- SOURCE_ID \| locator \| claim` | 0 |
| Abstention | Cites the passages checked | 0 |

## 3. Model and budget compliance

| Rule | How it is met | Where |
|---|---|---|
| One generative model, at most about 3.2B parameters | Qwen3.5-2B, GGUF Q4_K_M, 1.943B parameters, Apache-2.0, served by llama.cpp (pinned tag b13146). `scripts/check_model.py` reads the GGUF header and stops the run (exit 4) if the model is over 3.2B | `scripts/setup_linux.sh`, `scripts/run_all.sh`, `scripts/check_model.py` |
| At most 15 calls and 12,000 generated tokens per question | Hard limits in code; the default soft budget is 8 calls and 6,000 tokens. A failed call still counts. Thinking mode is off | `src/cityqa/llm.py` (`HARD_MAX_CALLS`, `HARD_MAX_GEN_TOKENS`) |
| Calls logged for audit | Every call: question ID, call number, purpose, prompt and generated tokens, time | `logs/calls.jsonl`, `logs/answers.jsonl` |
| Measured use | Hard synthetic benchmark (30 questions): at most 2 calls and 114 generated tokens per question on Windows with a GPU; at most 3 calls and 663 tokens on the Linux CPU rerun | README, `docs/proof/linux_run_all_hard.log` |
| Non-generative tools only, besides the model | BM25, a sentence encoder, pandas, shapely, pyproj, Tesseract | `pyproject.toml`, `uv.lock` |
| Open-source tools only, no paid API, no AutoML | All local; no network calls at inference (`HF_HUB_OFFLINE=1` in the run) | `scripts/run_all.sh` |
| Test sources at inference only; no training; no hard-coded answers or IDs | No training code. Rules are generic patterns. Train.csv, Test.csv and other competition files are never indexed (tested) | `src/cityqa/run.py`, `tests/` |
| Only provided data | Indexes only the data folder | `src/cityqa/run.py` |
| Code licence | Apache-2.0; all dependencies permissive (the copyleft PDF library was removed) | `LICENSE`, `NOTICE` |

## 4. Rerun steps (Ubuntu 24.04, one RTX 4090, no internet at run time)

Put the competition files (Test.csv, SampleSubmission.md, SourceManifest.csv and the SourceMaterials zip) in
`data/raw`, then:

```bash
scripts/setup_linux.sh                                   # once, needs internet
scripts/run_all.sh data/raw submissions/submission.md    # offline
```

- `setup_linux.sh` installs build tools and Tesseract (with Albanian, Ukrainian, Macedonian, Serbian and Russian
  language packs), the Python environment from `uv.lock` (`uv sync --frozen`), builds llama-server (CUDA if
  `nvcc` is found, CPU otherwise), downloads the model and the encoder, and checks the model size.
- `run_all.sh` starts llama-server on 127.0.0.1 with all layers on the GPU and 4 parallel slots
  (`CITYQA_WORKERS=4`), runs the questions with resume after an interruption, and ends with a budget report and
  `VALID` when the file passes all format checks (UTF-8 without BOM, LF, every ID once, Evidence bullets).
- Exit codes: 1 = Test.csv or llama-server missing or server never healthy; 2 = SampleSubmission.md layout not
  understood; 3 = multilingual encoder missing (or set `CITYQA_NO_DENSE=1`); 4 = model unreadable or over 3.2B.
- Hardware: any NVIDIA GPU with 4 GB or more (model 1.4 GB plus KV cache), 8 GB RAM, about 3 GB disk plus the
  extracted sources. CPU-only works but is slow: on CPU the LLM read timeout is raised to 600 s automatically.

**Measured runtimes (synthetic 30-question benchmark, 9 sources):**
- Windows laptop, 4 GB laptop GPU, 1 worker: about 5 minutes, including a one-off 69 s dense index build.
- Linux (WSL Ubuntu, fresh clone, `setup_linux.sh` then `run_all.sh`), CPU-only llama.cpp, 4 workers: 21 minutes,
  exit 0, 30/30 answers, VALID. Log: `docs/proof/linux_run_all_hard.log`.
- On a 4090 with 4 workers it should be several times faster than the laptop. **Not measured.**

## 5. Results

| Set | Score | Notes |
|---|---|---|
| Hard synthetic benchmark, 30 questions in English, Albanian, Ukrainian, Macedonian | 0.983 (Windows, GPU); 0.950 (Linux, CPU) | Our own proxy scorer (`tests/eval_train.py`). The rule fixes were driven by these same questions, so this is not a held-out score |
| Blind Zindi-style set, 24 questions in 5 languages, new cities and documents, frozen before scoring | 0.60 | Written by a separate author with independent reference answers; the failures are recorded in `tests/audit-log.md` |
| Train.csv (9 real questions), first run on 13 Dec | First run 0.00 on our strict proxy; 0.85 on the same 9 questions after general fixes (not blind, the failures guided the fixes) | Keyword retrieval only at first run. Failure causes: Finnish workbook headers not detected, multi-part questions answered in part, row lookups answered as counts, abstentions where the source was found, polygon area not computed. Fixes for these causes are general rules, not per-question answers; see `tests/audit-log.md` |
| Public leaderboard | Not published | No leaderboard score is claimed here |

## 6. Known limits

- **Real data is much harder than our synthetic sets.** The synthetic scores (0.95-0.98) do not carry over: the
  first run on the 9 real Train questions scored 0.00 on our strict proxy (0.85 after general fixes, not a blind result). Real questions are long, multi-part and
  set conventions in a Context field; our rules were fitted to shorter synthetic questions.
- **Spatial questions are weak.** The engine does not yet compute distances or point-in-polygon on the Zindi
  route (`tools/spatial.py` exists but is not wired into the pipeline).
- **Trigger phrases are mostly English** for compose and some table rules; other languages rely on retrieval and
  the model.
- **The encoder is small** (MiniLM-L12) and may be weak for Albanian and Macedonian retrieval.
- **No reranker.** A cross-encoder reranker is allowed but not used.
- **pypdfium2 4.30.1 is yanked on PyPI** for a text-extraction regression; on our test PDFs its output matched the
  previous library byte for byte.
- **4090 runtime not measured** (see section 4).

## 7. Reproducibility notes

- All versions pinned: `uv.lock` for Python, llama.cpp tag `b13146`, model file checked by its header.
- The source cache carries a data fingerprint, so a run on new data never reuses another folder's sources or
  answers.
- The code used for the selected submissions is the tagged release of this repository.
