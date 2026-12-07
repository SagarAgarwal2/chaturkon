"""
ARC Pulse API.

Reads the nightly batch output (artifacts/pulse.json) and the days-to-sell
model, and serves the T1-style app. Read-only against dealer data: the only
thing it writes is the feedback log that retrains the models.

Run:  uvicorn api.main:app --reload --port 8000      (from the repo root)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DIST = ROOT / "web" / "dist"

app = FastAPI(title="ARC Pulse API", version="0.1.0",
              description="Predict → Explain → Recommend, beside Tekion ARC. Prototype on synthetic ARC-shaped data.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_state: dict = {}


def load_state():
    _state["pulse"] = json.loads((ART / "pulse.json").read_text())
    m = xgb.XGBRegressor()
    m.load_model(ART / "dts_xgb.json")
    _state["dts_model"] = m
    _state["dts_features"] = json.loads((ART / "dts_model.json").read_text())["features"]
    _state["cars"] = {c["vehicle_id"]: c for c in _state["pulse"]["dts"]["flagged"]}


@app.on_event("startup")
def _startup():
    load_state()


def P():
    return _state["pulse"]


# ---------------------------------------------------------------- summary
@app.get("/api/health")
def health():
    return {"ok": True, "as_of": P()["meta"]["as_of"], "checks": P()["meta"].get("checks")}


@app.get("/api/summary")
def summary():
    p = P()
    return {"meta": p["meta"], "value": p["value"], "actions": p["actions"], "stores": p["stores"]}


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
        return {"store_id": store_id, "root_causes": [], "message": "No KPI is outside its peer range.", "cells": cells}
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
    c = _state["cars"].get(vehicle_id)
    if not c:
        raise HTTPException(404, "vehicle not in the attention list")
    return c


class WhatIf(BaseModel):
    vehicle_id: str
    changes: dict[str, float]


@app.post("/api/dts/whatif")
def whatif(req: WhatIf):
    c = _state["cars"].get(req.vehicle_id)
    if not c:
        raise HTTPException(404, "vehicle not in the attention list")
    feats = _state["dts_features"]
    allowed = {"price_to_market_pct", "photo_count", "has_interior_photos", "listing_completeness_pct", "photo_quality"}
    bad = set(req.changes) - allowed
    if bad:
        raise HTTPException(400, f"not a lever: {sorted(bad)} (the tool explains ageing; it does not change car facts)")
    x = dict(c["features"])
    x.update(req.changes)
    X = np.array([[x[f] for f in feats]], dtype=np.float32)
    new = float(_state["dts_model"].predict(X)[0])
    saved = c["forecast"] - new
    return {"vehicle_id": req.vehicle_id, "forecast_before": c["forecast"], "forecast_after": round(new, 1),
            "days_saved": round(saved, 1), "rupees_saved": round(max(0.0, saved) * c["holding_cost_per_day"])}


# ---------------------------------------------------------------- 2.4 F&I
@app.get("/api/fni")
def fni(view: str = "controlled"):
    f = dict(P()["fni"])
    f["view"] = view
    return f


@app.get("/api/fni/advisor/{advisor_id}")
def advisor(advisor_id: str):
    a = next((x for x in P()["fni"]["advisors"] if x["advisor_id"] == advisor_id), None)
    if not a:
        raise HTTPException(404, "unknown advisor")
    card = next((c for c in P()["fni"]["cards"] if c["advisor_id"] == advisor_id), None)
    return {"advisor": a, "card": card}


# ---------------------------------------------------------------- T1 questions
INTENTS = [
    ("churn", r"call|churn|lapse|win.?back|customer|service due|retain"),
    ("benchmark", r"store\s*\d+|peer|below|benchmark|compare|why is"),
    ("dts", r"car|stock|ageing|aging|lot|inventory|days.to.sell|listing"),
    ("fni", r"advisor|f&i|fni|add.?on|review|insurance|fair"),
]


@app.get("/api/ask")
def ask(q: str):
    ql = q.lower()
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
    return {"intent": None, "answer": "Try: “Who should we call this week?”, “Why is Store 4 below its peers?”, "
                                      "“Which cars need attention today?” or “Which advisors need a review?”"}


# ---------------------------------------------------------------- feedback loop + nightly batch
class Feedback(BaseModel):
    card_id: str
    outcome: str  # e.g. "offer_taken", "car_sold", "flag_cleared", "not_useful"
    note: str | None = None


@app.post("/api/feedback")
def feedback(fb: Feedback):
    rec = {"ts": datetime.utcnow().isoformat(), **fb.model_dump()}
    with open(ART / "feedback.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return {"ok": True, "logged": rec, "note": "Picked up by the next nightly batch as a training label."}


@app.post("/api/refresh")
def refresh():
    """Re-run the nightly batch (pipeline/run_all.py) and reload."""
    r = subprocess.run([sys.executable, str(ROOT / "pipeline" / "run_all.py")], cwd=ROOT / "pipeline",
                       capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise HTTPException(500, r.stderr[-2000:])
    load_state()
    return {"ok": True, "log": r.stdout[-2000:]}


# ---------------------------------------------------------------- serve the built app
# Mounted last so /api/* wins. dist/ holds index.html + pulse.json + dts_model.json.
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="app")
