"""Shared loading from Dataset C (dataset final/arc_pulse.sqlite), governed metrics, and rupee assumptions."""
from __future__ import annotations

import json
import sqlite3
import warnings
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
WINDOW_START = pd.Timestamp("2026-09-01")  # "current" window = last 3 months

# --- Rupee assumptions (editable; every ₹ figure in the app traces to these) ---
ASSUMPTIONS = {
    "service_gross_margin": 0.45,          # gross profit share of an RO
    "visits_per_year": 2.0,                # services per retained customer per year
    "retained_years": 3.0,                 # remaining service life a won-back customer is worth
    "holding_cost_pct_per_day": 0.0008,    # 0.08% of list price per day on lot
    "best_practice": {                     # what "good" looks like for a used-car listing
        "photo_count": 24, "has_interior_photos": 1, "listing_completeness_pct": 95,
        "photo_quality": 4, "price_to_market_pct": 0.0,
    },
}


def connect_ro() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Missing Dataset C database: {DB_PATH}")
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)


def query(sql: str, dates: tuple[str, ...] = ()) -> pd.DataFrame:
    with connect_ro() as db:
        df = pd.read_sql_query(sql, db)
    for c in dates:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def stores() -> pd.DataFrame:
    return query(
        "SELECT id AS store_id, store_name, city, tier, size, brand, bays, monthly_enquiries, label "
        "FROM store ORDER BY id"
    )


def load_feedback() -> pd.DataFrame:
    """Read logged T1 actions/outcomes from artifacts/feedback.jsonl."""
    fb_path = ARTIFACTS / "feedback.jsonl"
    if not fb_path.exists():
        return pd.DataFrame(columns=["ts", "card_id", "outcome", "note"])
    rows = []
    for line in fb_path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["ts", "card_id", "outcome", "note"])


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


def robust_spread(values: np.ndarray, median: float, floor_frac: float = 0.04) -> float:
    mad = np.median(np.abs(values - np.median(values))) * 1.4826
    return max(mad, abs(median) * floor_frac, 1e-9)


def holm(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj
