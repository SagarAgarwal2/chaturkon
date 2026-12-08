"""
ARC Pulse API.

Addresses Engineering & Product gaps G23–G27, G32:
- Serves pulse.json and dts_model.json directly from `artifacts/` (never relies on pipeline writing into web/dist).
- Role/API-key guard on write/refresh endpoints (`X-Pulse-Role` or `X-API-Key`).
- Non-blocking locked background refresh + atomic in-memory swap of `_state`.
- UUID4 append-only feedback events with undo references (`reverts_event_id`) + card lifecycle endpoint.
- Exact LogNormal AFT conditional remaining days inside `/api/dts/whatif`.
- Honest Ask Pulse fallback returning only the 4 canonical questions when no strong match hits.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import xgboost as xgb
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DIST = ROOT / "web" / "dist"
sys.path.insert(0, str(ROOT / "pipeline"))

from common import fold_feedback  # noqa: E402
from days_to_sell import AFT_SIGMA, conditional_remaining_stats  # noqa: E402

ALLOWED_ROLES = {"admin", "manager", "advisor"}
API_KEY = os.environ.get("ARC_PULSE_API_KEY", "")

app = FastAPI(
    title="ARC Pulse API",
    version="0.2.0",
    description="Predict → Explain → Recommend beside Tekion ARC. Validated against Dataset C.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_state_lock = threading.Lock()
_refresh_lock = threading.Lock()
_refresh_status: dict = {"running": False, "last_finished_at": None, "last_error": None}
_state: dict = {}


def load_state() -> dict:
    pulse = json.loads((ART / "pulse.json").read_text())
    model_meta = json.loads((ART / "dts_model.json").read_text())
    booster = xgb.Booster()
    booster.load_model(ART / "dts_xgb.json")
    new_state = {
        "pulse": pulse,
        "dts_booster": booster,
        "dts_features": model_meta["features"],
        "dts_sigma": float(model_meta.get("aft_sigma", AFT_SIGMA)),
        "cars": {c["vehicle_id"]: c for c in pulse["dts"]["flagged"]},
    }
    with _state_lock:
        _state.clear()
        _state.update(new_state)
    return _state


@app.on_event("startup")
def _startup():
    if (ART / "pulse.json").exists():
        load_state()


def P() -> dict:
    with _state_lock:
        if "pulse" not in _state:
            raise HTTPException(503, "Batch artifacts not loaded yet")
        return _state["pulse"]


def require_write_auth(x_pulse_role: str | None = None, x_api_key: str | None = None):
    if API_KEY and x_api_key == API_KEY:
        return "api-key"
    if x_pulse_role and x_pulse_role.lower() in ALLOWED_ROLES:
        if not API_KEY:
            return x_pulse_role.lower()
    if API_KEY:
        raise HTTPException(401, "Missing or invalid X-API-Key")
    raise HTTPException(401, "Missing valid X-Pulse-Role header (admin | manager | advisor)")


# ---------------------------------------------------------------- Decoupled artifact serving (G26)
@app.get("/pulse.json")
def serve_pulse_json():
    p = ART / "pulse.json"
    if not p.exists():
        raise HTTPException(404, "artifacts/pulse.json not built")
    return FileResponse(p, media_type="application/json")


@app.get("/dts_model.json")
def serve_dts_model_json():
    p = ART / "dts_model.json"
    if not p.exists():
        raise HTTPException(404, "artifacts/dts_model.json not built")
    return FileResponse(p, media_type="application/json")


# ---------------------------------------------------------------- summary & trust
@app.get("/api/health")
def health():
    m = P()["meta"]
    return {"ok": True, "as_of": m["as_of"], "run_id": m["run_id"], "checks": m.get("checks")}


@app.get("/api/summary")
def summary():
    p = P()
    return {"meta": p["meta"], "value": p["value"], "actions": p["actions"], "stores": p["stores"]}


@app.get("/api/trust")
def trust():
    p = P()
    return {"meta": p["meta"], "trust": p["trust"]}


# ---------------------------------------------------------------- 2.2 benchmarking
@app.get("/api/benchmark")
def benchmark(view: str = "peer"):
    b = dict(P()["benchmark"])
    if view not in ("peer", "flat"):
        raise HTTPException(400, "view must be 'peer' or 'flat'")
    b["view"] = view
    return b


@app.get("/api/benchmark/root-cause/{store_id}")
def root_cause(store_id: int):
    rcs = [r for r in P()["benchmark"]["root_causes"] if r["store_id"] == store_id]
    if not rcs:
        cells = [c for c in P()["benchmark"]["cells"] if c["store_id"] == store_id]
        insuff = [c for c in cells if c.get("status") == "insufficient_data"]
        msg = (
            insuff[0]["insufficient_note"]
            if insuff
            else "No KPI is outside its peer range."
        )
        return {"store_id": store_id, "root_causes": [], "message": msg, "cells": cells}
    return {"store_id": store_id, "root_causes": rcs}


# ---------------------------------------------------------------- 2.1 churn
@app.get("/api/churn")
def churn():
    c = dict(P()["churn"])
    c.pop("call_list", None)
    return c


@app.get("/api/churn/call-list")
def call_list(limit: int = 25, store_id: int | None = None):
    rows = P()["churn"]["call_list"]
    if store_id:
        rows = [r for r in rows if r["store_id"] == store_id]
    return rows[:limit]


# ---------------------------------------------------------------- 2.3 days-to-sell
@app.get("/api/dts")
def dts():
    d = dict(P()["dts"])
    d["flagged"] = [{k: v for k, v in c.items() if k not in ("features",)} for c in d["flagged"]]
    return d


@app.get("/api/dts/car/{vehicle_id}")
def car(vehicle_id: str):
    with _state_lock:
        c = _state.get("cars", {}).get(vehicle_id)
    if not c:
        raise HTTPException(404, "vehicle not in the attention list")
    return c


class WhatIf(BaseModel):
    vehicle_id: str
    changes: dict[str, float]


@app.post("/api/dts/whatif")
def whatif(req: WhatIf):
    with _state_lock:
        c = _state.get("cars", {}).get(req.vehicle_id)
        booster = _state.get("dts_booster")
        feats = _state.get("dts_features")
        sigma = _state.get("dts_sigma", AFT_SIGMA)
    if not c or booster is None:
        raise HTTPException(404, "vehicle not in the attention list")
    allowed = {"price_to_market_pct", "photo_count", "has_interior_photos", "listing_completeness_pct", "photo_quality"}
    bad = set(req.changes) - allowed
    if bad:
        raise HTTPException(400, f"not a lever: {sorted(bad)} (the tool explains ageing; it does not change car facts)")
    x = dict(c["features"])
    x.update(req.changes)
    X = np.array([[x[f] for f in feats]], dtype=np.float32)
    dm = xgb.DMatrix(X, feature_names=feats)
    new_total_med = float(booster.predict(dm)[0])
    new_rem, p25, p75 = conditional_remaining_stats(math.log(max(new_total_med, 1.0)), sigma, c["days_on_lot"])
    saved = c["forecast"] - new_rem
    return {
        "vehicle_id": req.vehicle_id,
        "forecast_before": c["forecast"],
        "forecast_after": round(new_rem, 1),
        "p25_after": round(p25),
        "p75_after": round(p75),
        "days_saved": round(saved, 1),
        "rupees_saved": round(max(0.0, saved) * c["holding_cost_per_day"]),
    }


# ---------------------------------------------------------------- 2.4 F&I
@app.get("/api/fni")
def fni(view: str = "controlled"):
    f = dict(P()["fni"])
    if view not in ("controlled", "raw"):
        raise HTTPException(400, "view must be 'controlled' or 'raw'")
    f["view"] = view
    return f


@app.get("/api/fni/advisor/{advisor_id}")
def advisor(advisor_id: str):
    a = next((x for x in P()["fni"]["advisors"] if x["advisor_id"] == advisor_id), None)
    if not a:
        raise HTTPException(404, "unknown advisor")
    card = next((c for c in P()["fni"]["cards"] if c["advisor_id"] == advisor_id), None)
    return {"advisor": a, "card": card}


# ---------------------------------------------------------------- Ask Pulse (G32 strict routing)
CANONICAL_QUESTIONS = [
    {"q": "Who should we call this week?", "intent": "churn"},
    {"q": "Why is Store 4 below its peers?", "intent": "benchmark"},
    {"q": "Which cars need attention today?", "intent": "dts"},
    {"q": "Which advisors need a review?", "intent": "fni"},
]

INTENTS = [
    ("churn", r"\b(who should we call|call list|win.?back|churn|persuadable|service due)\b"),
    ("benchmark", r"\b(store\s*\d+|why is store|peer|benchmark|promise miss)\b"),
    ("dts", r"\b(used cars?|ageing|aging|on the lot|days.to.sell|need attention today)\b"),
    ("fni", r"\b(advisor|f&i|fni|disclosure|mis.?sell|conduct review)\b"),
]


@app.get("/api/ask")
def ask(q: str):
    ql = q.lower().strip()
    intent = next((name for name, pat in INTENTS if re.search(pat, ql)), None)
    p = P()
    if intent == "benchmark":
        m = re.search(r"store\s*(\d+)", ql)
        sid = int(m.group(1)) if m else p["benchmark"]["root_causes"][0]["store_id"]
        return {"intent": intent, "answer": root_cause(sid)}
    if intent == "churn":
        return {"intent": intent, "answer": call_list(10)}
    if intent == "dts":
        return {"intent": intent, "answer": [{k: v for k, v in c.items() if k != "features"} for c in p["dts"]["flagged"][:10]]}
    if intent == "fni":
        return {"intent": intent, "answer": p["fni"]["cards"]}
    return {
        "intent": None,
        "message": "I can answer these four operational questions reliably:",
        "suggested_questions": CANONICAL_QUESTIONS,
    }


# ---------------------------------------------------------------- Authenticated UUID Feedback + Lifecycle + Refresh (G24, G27)
class Feedback(BaseModel):
    card_id: str
    outcome: str
    reverts_event_id: str | None = None
    note: str | None = None


@app.post("/api/feedback")
def feedback(
    fb: Feedback,
    x_pulse_role: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    actor = require_write_auth(x_pulse_role, x_api_key)
    event_id = str(uuid.uuid4())
    rec = {
        "event_id": event_id,
        "ts": datetime.now(timezone.utc).isoformat(),
        "actor": actor,
        **fb.model_dump(),
    }
    with open(ART / "feedback.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    _, active = fold_feedback()
    return {"ok": True, "event_id": event_id, "logged": rec, "active_count": len(active)}


class CardTransition(BaseModel):
    stage: Literal["new", "sent", "acknowledged", "done", "outcome_measured", "closed"]
    note: str | None = None


@app.post("/api/cards/{card_id}/transition")
def transition_card(
    card_id: str,
    body: CardTransition,
    x_pulse_role: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    actor = require_write_auth(x_pulse_role, x_api_key)
    rec = {
        "event_id": str(uuid.uuid4()),
        "ts": datetime.now(timezone.utc).isoformat(),
        "actor": actor,
        "card_id": card_id,
        "stage": body.stage,
        "note": body.note,
    }
    with open(ART / "card_lifecycle.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return {"ok": True, "card_id": card_id, "stage": body.stage, "event_id": rec["event_id"]}


def _run_refresh_worker():
    try:
        r = subprocess.run(
            [sys.executable, str(ROOT / "pipeline" / "run_all.py")],
            cwd=ROOT / "pipeline",
            capture_output=True,
            text=True,
            timeout=900,
        )
        if r.returncode != 0:
            _refresh_status["last_error"] = r.stderr[-1000:]
        else:
            load_state()
            _refresh_status["last_error"] = None
            _refresh_status["last_finished_at"] = datetime.now(timezone.utc).isoformat()
    finally:
        _refresh_status["running"] = False
        _refresh_lock.release()


@app.post("/api/refresh")
def refresh(
    x_pulse_role: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    require_write_auth(x_pulse_role, x_api_key)
    if not _refresh_lock.acquire(blocking=False):
        raise HTTPException(409, "Batch refresh is already running")
    _refresh_status["running"] = True
    t = threading.Thread(target=_run_refresh_worker, daemon=True)
    t.start()
    return {"ok": True, "status": "started"}


@app.get("/api/refresh/status")
def refresh_status():
    return dict(_refresh_status)


if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="app")
