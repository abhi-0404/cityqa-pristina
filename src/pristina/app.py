"""Route Evidence Assistant: local planner page for the synthetic Pristina demo.

    python -m pristina.app        # http://127.0.0.1:8000 (port: env PRISTINA_PORT)

Everything is local and offline: one HTML page, a JSON API, the cityqa engine over demo/pristina/data and
an optional llama-server (env CITYQA_LLM_URL, default http://127.0.0.1:8080). The tool only suggests
reviews; planners accept or dismiss each flag and nothing here changes a route.

Environment (all optional): PRISTINA_DATA, PRISTINA_STATE, PRISTINA_WORK, PRISTINA_PORT, PRISTINA_NO_DENSE.
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from .engine import Engine
from .flags import compute_flags, flags_to_markdown

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "demo" / "pristina"
INDEX_HTML = PACK / "static" / "index.html"


def data_dir() -> Path:
    return Path(os.environ.get("PRISTINA_DATA") or PACK / "data")


def state_dir() -> Path:
    return Path(os.environ.get("PRISTINA_STATE") or PACK / "state")


def work_dir() -> Path:
    return Path(os.environ.get("PRISTINA_WORK") or PACK / "work")


# ---------------------------------------------------------------- engine (built once, in the background)
_engine: Engine | None = None
_engine_key: tuple[str, str] | None = None
_engine_lock = threading.Lock()


def get_engine() -> Engine:
    """The engine for the current data and work folders; created and started on first use."""
    global _engine, _engine_key
    key = (str(data_dir()), str(work_dir()))
    with _engine_lock:
        if _engine is None or _engine_key != key:
            _engine, _engine_key = Engine(data_dir(), work_dir()), key
        _engine.start()
        return _engine


# ---------------------------------------------------------------- flags and decisions
_flag_cache: dict = {}
_flag_lock = threading.Lock()
_decision_lock = threading.Lock()


def _data_stamp(d: Path) -> tuple:
    return tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(d.iterdir()) if p.is_file())


def current_flags() -> list[dict]:
    """compute_flags on the data folder, recomputed only when a data file changes."""
    d = data_dir()
    stamp = (str(d), _data_stamp(d))
    with _flag_lock:
        if _flag_cache.get("stamp") != stamp:
            _flag_cache["flags"] = compute_flags(d)
            _flag_cache["stamp"] = stamp
        return _flag_cache["flags"]


def load_decisions() -> dict:
    path = state_dir() / "decisions.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def save_decisions(decisions: dict) -> None:
    """Atomic: write a temp file in the same folder, then replace."""
    folder = state_dir()
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"decisions.json.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_text(json.dumps(decisions, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, folder / "decisions.json")


def is_synthetic() -> bool:
    try:
        gj = json.loads((data_dir() / "new_zones.geojson").read_text(encoding="utf-8"))
        return bool(gj.get("synthetic", False))
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------- API
@asynccontextmanager
async def lifespan(_: FastAPI):
    get_engine()   # start building the index in the background; the page is usable straight away
    yield


app = FastAPI(title="Route Evidence Assistant (synthetic demo)", lifespan=lifespan)


class DecisionBody(BaseModel):
    decision: Literal["accept", "dismiss", "pending"]
    note: str = Field(default="", max_length=2000)


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.get("/", include_in_schema=False)
def index() -> Response:
    if not INDEX_HTML.exists():
        raise HTTPException(404, "index.html is missing")
    return FileResponse(INDEX_HTML, media_type="text/html; charset=utf-8")


@app.get("/api/flags")
def api_flags() -> dict:
    decisions = load_decisions()
    out = []
    for f in current_flags():
        d = decisions.get(f["id"]) or {}
        out.append({**f, "decision": d.get("decision", "pending"), "note": d.get("note", ""),
                    "decided_at": d.get("decided_at")})
    states = [f["decision"] for f in out]
    return {"synthetic": is_synthetic(), "flags": out,
            "counts": {"total": len(out), "accept": states.count("accept"), "dismiss": states.count("dismiss"),
                       "pending": states.count("pending")}}


@app.post("/api/flags/{flag_id}/decision")
def api_decide(flag_id: str, body: DecisionBody) -> dict:
    if flag_id not in {f["id"] for f in current_flags()}:
        raise HTTPException(404, f"unknown flag {flag_id}")
    with _decision_lock:
        decisions = load_decisions()
        if body.decision == "pending":
            decisions.pop(flag_id, None)
        else:
            decisions[flag_id] = {"decision": body.decision, "note": body.note.strip(),
                                  "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        save_decisions(decisions)
    return {"id": flag_id, "decision": body.decision, "note": body.note.strip()}


@app.get("/api/memo")
def api_memo() -> Response:
    md = flags_to_markdown(current_flags(), load_decisions())
    return Response(md, media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="review-memo.md"'})


@app.post("/api/ask")
def api_ask(body: AskBody) -> dict:
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "question is empty")
    try:
        return get_engine().ask(question)
    except Exception as exc:   # ask() should never raise; stay up regardless
        return {"answer": f"The assistant could not answer ({type(exc).__name__}).", "evidence": [],
                "route": "error", "mode": "evidence-only", "seconds": 0.0}


@app.get("/api/health")
def api_health() -> dict:
    eng = get_engine()
    return {"ok": True, "engine_ready": eng.status == "ready", "engine_status": eng.status,
            "engine_error": eng.error, "chunks": eng.n_chunks, "dense_retrieval": eng.dense_on,
            "model_reachable": eng.model_reachable(), "synthetic": is_synthetic()}


@app.get("/api/map")
def api_map() -> dict:
    """Stops and new zones as plain lon/lat, with the flagged ones marked, for the inline SVG map."""
    d = data_dir()
    flags = current_flags()
    stop_flags: dict[str, list[str]] = {}
    zone_flags: dict[str, list[str]] = {}
    for f in flags:
        bucket = {"stop": stop_flags, "zone": zone_flags}.get(f["target"]["type"])
        if bucket is not None:
            bucket.setdefault(f["target"]["id"], []).append(f["id"])
    stops = pd.read_csv(d / "stops.txt", dtype=str, keep_default_na=False, encoding="utf-8")
    gj = json.loads((d / "new_zones.geojson").read_text(encoding="utf-8"))
    zones = []
    for feat in gj["features"]:
        geom, props = feat["geometry"], feat["properties"]
        ring = geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"][0][0]
        zid = props["zone_id"]
        zones.append({"id": zid, "name": props["name"], "population": props.get("population_estimate"),
                      "ring": [[float(x), float(y)] for x, y in ring], "flagged": zid in zone_flags,
                      "flag_ids": zone_flags.get(zid, [])})
    return {"synthetic": bool(gj.get("synthetic", False)),
            "stops": [{"id": r.stop_id, "name": r.stop_name, "lon": float(r.stop_lon), "lat": float(r.stop_lat),
                       "flagged": r.stop_id in stop_flags, "flag_ids": stop_flags.get(r.stop_id, [])}
                      for r in stops.itertuples()],
            "zones": zones}


@app.exception_handler(Exception)
async def unhandled(_, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": f"{type(exc).__name__}"}, status_code=500)


def main() -> None:
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PRISTINA_PORT", "8000")), log_level="info")


if __name__ == "__main__":
    main()
