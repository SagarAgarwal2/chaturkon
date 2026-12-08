"""Shared loading from Dataset C (dataset final/arc_pulse.sqlite), statistical helpers, event folding, and governed assumptions."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import warnings
from contextlib import closing
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"  # legacy Dataset A folder (kept untouched)
DATASET_C = ROOT / "dataset final"
DB_PATH = DATASET_C / "arc_pulse.sqlite"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

AS_OF = pd.Timestamp("2026-11-30")
WINDOW_START = pd.Timestamp("2026-09-01")  # trailing 3 months

# Explicit economic & merchandising assumptions with source derivations (G3, G18)
ASSUMPTIONS = {
    "service_gross_margin": 0.45,            # gross margin share of a repair order
    "visits_per_year": 2.0,                  # reference annual workshop visits per active owner
    "retained_years": 3.0,                   # upside 3-year horizon (footnoted only, not headline)
    "voucher_labour_share": 0.50,            # typical labour share of periodic RO bill
    "voucher_discount_pct": 0.15,            # offer: 15% off labour + free 30-point check
    "voucher_check_cost_inr": 150.0,         # bay/technician overhead per redeemed 30-point check
    "holding_cost_pct_per_day": 0.0008,      # 0.08%/day derived from formula below
    "holding_cost_components": {
        "floor_plan_annual_pct": 11.5,       # Indian dealer floor-plan working capital ~11.5% p.a. (0.0315%/day)
        "depreciation_annual_pct": 15.0,     # Used vehicle monthly depreciation ~1.25%/mo = 15% p.a. (0.0411%/day)
        "lot_care_daily_pct": 0.0074,        # Washing, insurance & yard space ~0.0074%/day (total 0.080%/day)
        "citation": "RBI/dealer floor-plan benchmark (11.5% p.a.) + 15% p.a. used-car value decay + yard care",
    },
    "best_practice": {
        "photo_count": 24,
        "has_interior_photos": 1,
        "listing_completeness_pct": 95,
        "photo_quality": 4,
        "price_to_market_pct": 0.0,
    },
}


def current_db_path(db_path: Path | str | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_p = os.environ.get("ARC_PULSE_DB")
    return Path(env_p) if env_p else DB_PATH


def connect_ro(db_path: Path | str | None = None) -> sqlite3.Connection:
    p = current_db_path(db_path)
    if not p.exists():
        raise FileNotFoundError(f"Missing Dataset C database: {p}")
    return sqlite3.connect(f"file:{p}?mode=ro", uri=True)


def query(sql: str, dates: tuple[str, ...] = (), db_path: Path | str | None = None) -> pd.DataFrame:
    with closing(connect_ro(db_path)) as db:
        df = pd.read_sql_query(sql, db)
    for c in dates:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def stores(db_path: Path | str | None = None) -> pd.DataFrame:
    return query(
        "SELECT id AS store_id, store_name, city, tier, size, brand, bays, monthly_enquiries, label "
        "FROM store ORDER BY id",
        db_path=db_path,
    )


def load_raw_feedback(fb_path: Path | None = None) -> list[dict]:
    p = fb_path or (ARTIFACTS / "feedback.jsonl")
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rows.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    return rows


def fold_feedback(fb_path: Path | None = None) -> tuple[pd.DataFrame, dict[str, dict]]:
    """
    Fold append-only UUID feedback events deterministically into current active card states (G24).

    Supports both explicit `reverts_event_id` references and `outcome == "undone"` on `card_id`.
    """
    raw = load_raw_feedback(fb_path)
    active_by_event: dict[str, dict] = {}
    active_by_card: dict[str, dict] = {}
    for ev in raw:
        cid = ev.get("card_id")
        if not cid:
            continue
        outcome = ev.get("outcome")
        rev = ev.get("reverts_event_id")
        if outcome == "undone":
            if rev and rev in active_by_event:
                reverted_card = active_by_event.pop(rev).get("card_id")
                if reverted_card and active_by_card.get(reverted_card, {}).get("event_id") == rev:
                    active_by_card.pop(reverted_card, None)
            else:
                prev = active_by_card.pop(cid, None)
                if prev and prev.get("event_id") in active_by_event:
                    active_by_event.pop(prev["event_id"], None)
        else:
            eid = ev.get("event_id")
            if eid:
                active_by_event[eid] = ev
            active_by_card[cid] = ev

    active_rows = list(active_by_card.values())
    df = pd.DataFrame(active_rows) if active_rows else pd.DataFrame(columns=["ts", "event_id", "card_id", "outcome", "note"])
    return df, active_by_card


def load_feedback(fb_path: Path | None = None) -> pd.DataFrame:
    df, _ = fold_feedback(fb_path)
    return df


def inr(x: float) -> str:
    """Format rupees the Indian way: ₹4.2 L, ₹1.3 Cr, ₹8,400."""
    x = float(x)
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e7:
        return f"{sign}₹{x / 1e7:.2f} Cr"
    if x >= 1e5:
        return f"{sign}₹{x / 1e5:.1f} L"
    s = f"{x:,.0f}"
    if len(s.replace(",", "")) > 3:
        n = s.replace(",", "")
        head, tail = n[:-3], n[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return f"{sign}₹{s}"


def robust_spread(values: np.ndarray, floor_abs: float = 1e-6) -> float:
    """MAD-scaled dispersion with explicit KPI-unit floor (G11)."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return floor_abs
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25)) / 1.349 if len(arr) >= 4 else 0.0
    return max(mad, iqr, floor_abs)


def holm(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (FWER)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted q-values (FDR control across KPI × store grid, G10)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    q = np.empty(m)
    running = 1.0
    for rev_rank, idx in enumerate(reversed(order)):
        rank = m - rev_rank
        val = (m / rank) * p[idx]
        running = min(running, val)
        q[idx] = min(1.0, running)
    return q


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=3)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return "untracked"
