"""
2.3 Days-to-sell anomaly explainer (Dataset C).

- Trains on mature cohorts (listed_on <= 2026-09-15, sold) using each car's
  INITIAL listing snapshot (observed_on = listed_on) to avoid reactive
  price-cut / photo-upload remediation leakage.
- Reports honest out-of-time MAE (listed < 2026-06-15 vs 2026-06-15..2026-09-15)
  before fitting on all mature sold cars.
- Scores active unsold cars on the lot (censored == 1) using their LATEST
  snapshot so forecasts and what-if levers reflect today's listing state.
- Exports the 220 XGBoost trees to artifacts/dts_model.json for browser parity.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import mean_absolute_error

from common import ARTIFACTS, ASSUMPTIONS, query, stores

LEVERS = [
    "price_to_market_pct",
    "photo_count",
    "has_interior_photos",
    "listing_completeness_pct",
    "photo_quality",
]
LEVER_LABEL = {
    "price_to_market_pct": "Price vs market",
    "photo_count": "Photo count",
    "has_interior_photos": "Interior photos",
    "listing_completeness_pct": "Listing completeness",
    "photo_quality": "Photo quality",
}
INTRINSIC_LABEL = {
    "vehicle_age": "Car age",
    "odometer_km": "Kilometres",
    "metro": "Store location",
    "intake_month": "Season",
    "seg_Hatchback": "Body type",
    "seg_Sedan": "Body type",
    "seg_Compact SUV": "Body type",
    "seg_Premium SUV": "Body type",
    "make_Popular": "Brand tier",
    "make_Mid": "Brand tier",
    "make_Premium": "Brand tier",
}
FEATURES = (
    ["vehicle_age", "odometer_km", "metro", "intake_month"]
    + [f"seg_{s}" for s in ["Hatchback", "Sedan", "Compact SUV", "Premium SUV"]]
    + [f"make_{m}" for m in ["Popular", "Mid", "Premium"]]
    + LEVERS
)


def load_inventory_snapshots():
    sold_init = query("""
        WITH first_snap AS (
            SELECT *, row_number() OVER (PARTITION BY listing_id ORDER BY observed_on ASC) AS rn
            FROM listing_snapshot
        )
        SELECT u.id AS vehicle_id, u.store_id, u.segment, u.make_group, u.model_year,
               u.odometer_km, u.condition_grade, u.listed_on AS intake_date, u.sold_on AS sold_date,
               o.duration_days AS days_to_sell, o.censored,
               f.list_price_lakh, f.market_price_lakh, f.price_to_market_pct,
               f.photo_count, f.has_interior_photos, f.listing_completeness_pct,
               f.photo_quality, f.inspection_published
        FROM used_listing u
        JOIN listing_outcome o ON o.id = u.id
        JOIN first_snap f ON f.listing_id = u.id AND f.rn = 1
        WHERE o.censored = 0 AND u.listed_on <= '2026-09-15'
    """, dates=("intake_date", "sold_date"))

    lot_latest = query("""
        WITH first_snap AS (
            SELECT listing_id, price_to_market_pct AS init_ptm, photo_count AS init_photos,
                   row_number() OVER (PARTITION BY listing_id ORDER BY observed_on ASC) AS rn
            FROM listing_snapshot
        ),
        last_snap AS (
            SELECT *, row_number() OVER (PARTITION BY listing_id ORDER BY observed_on DESC) AS rn
            FROM listing_snapshot
        )
        SELECT u.id AS vehicle_id, u.store_id, u.segment, u.make_group, u.model_year,
               u.odometer_km, u.condition_grade, u.listed_on AS intake_date,
               o.duration_days AS days_on_lot,
               l.list_price_lakh, l.market_price_lakh, l.price_to_market_pct,
               l.photo_count, l.has_interior_photos, l.listing_completeness_pct,
               l.photo_quality, l.inspection_published,
               f.init_ptm, f.init_photos
        FROM used_listing u
        JOIN listing_outcome o ON o.id = u.id
        JOIN last_snap l ON l.listing_id = u.id AND l.rn = 1
        JOIN first_snap f ON f.listing_id = u.id AND f.rn = 1
        WHERE o.censored = 1
    """, dates=("intake_date",))

    all_sold_median = float(
        query("SELECT duration_days FROM listing_outcome WHERE censored = 0").duration_days.median()
    )
    return sold_init, lot_latest, all_sold_median


def featurize(inv: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=inv.index)
    X["vehicle_age"] = 2026 - inv.model_year
    X["odometer_km"] = inv.odometer_km
    X["metro"] = inv.store_id.isin([1, 2, 3, 4, 5, 6]).astype(int)
    X["intake_month"] = pd.to_datetime(inv.intake_date).dt.month
    for s in ["Hatchback", "Sedan", "Compact SUV", "Premium SUV"]:
        X[f"seg_{s}"] = (inv.segment == s).astype(int)
    for m in ["Popular", "Mid", "Premium"]:
        X[f"make_{m}"] = (inv.make_group == m).astype(int)
    for c in LEVERS:
        X[c] = inv[c].astype(float)
    return X[FEATURES].astype(float)


def lever_text(f: str, v: float, bp: int) -> str:
    if f == "price_to_market_pct":
        return f"Listed {v:+.0f}% vs market" + (" (overpriced)" if v > 4 else "")
    if f == "photo_count":
        return f"Only {int(v)} photos (good listings have {bp})"
    if f == "has_interior_photos":
        return "No interior photos" if v == 0 else "Has interior photos"
    if f == "listing_completeness_pct":
        return f"Listing {int(v)}% complete"
    if f == "photo_quality":
        return f"Photo quality {int(v)}/5"
    return f


def run():
    sold_df, lot, median_sold_dts = load_inventory_snapshots()
    st = stores()
    label = st.set_index("store_id").label

    Xs = featurize(sold_df)
    ys = sold_df["days_to_sell"]

    # Honest out-of-time evaluation on mature cohorts
    oot_mask = sold_df.intake_date < pd.Timestamp("2026-06-15")
    Xtr, ytr = Xs[oot_mask], ys[oot_mask]
    Xte, yte = Xs[~oot_mask], ys[~oot_mask]

    xgb_params = dict(
        n_estimators=220, max_depth=4, learning_rate=0.05, subsample=0.9,
        colsample_bytree=0.9, min_child_weight=8, reg_lambda=3.0, random_state=11,
        objective="reg:squarederror",
    )
    eval_model = xgb.XGBRegressor(**xgb_params, base_score=float(ytr.mean())).fit(Xtr, ytr)
    mae = mean_absolute_error(yte, eval_model.predict(Xte))
    naive_mae = mean_absolute_error(yte, np.full(len(yte), ytr.mean()))

    # Fit final production model on all mature sold initial snapshots
    model = xgb.XGBRegressor(**xgb_params, base_score=float(ys.mean())).fit(Xs, ys)

    bp = ASSUMPTIONS["best_practice"]
    Xl = featurize(lot)
    lot["forecast"] = model.predict(Xl)
    Xbp = Xl.copy()
    for k, v in bp.items():
        Xbp[k] = v
    lot["best_practice_forecast"] = model.predict(Xbp)
    lot["holding_cost_per_day"] = lot.list_price_lakh * 1e5 * ASSUMPTIONS["holding_cost_pct_per_day"]
    lot["days_over"] = lot.days_on_lot - lot.best_practice_forecast
    lot["flag"] = (lot.days_over > 0) & (lot.forecast > lot.best_practice_forecast + 3)
    lot["remaining_excess_days"] = (lot.forecast - lot.best_practice_forecast).clip(lower=0)
    lot["cost_at_risk"] = lot.remaining_excess_days * lot.holding_cost_per_day

    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(Xl)
    base = float(np.atleast_1d(expl.expected_value)[0])

    cars = []
    for i, (vid, r) in enumerate(lot.iterrows()):
        contrib = pd.Series(sv[i], index=FEATURES)
        levers = []
        for f in LEVERS:
            Xo = Xl.loc[[vid]].copy()
            Xo[f] = bp[f]
            delta = float(r.forecast - model.predict(Xo)[0])
            levers.append({
                "lever": LEVER_LABEL[f], "key": f, "value": float(r[f]),
                "shap_days": round(float(contrib[f]), 1),
                "days_vs_best_practice": round(delta, 1),
                "text": lever_text(f, r[f], bp["photo_count"]),
            })
        intrinsic = (
            contrib.drop(LEVERS).rename(INTRINSIC_LABEL).groupby(level=0).sum()
            .sort_values(ascending=False)
        )
        cars.append({
            "vehicle_id": r.vehicle_id, "store_id": int(r.store_id), "store": label[r.store_id],
            "title": f"{int(r.model_year)} {r.make_group} {r.segment}",
            "segment": r.segment, "make_group": r.make_group, "model_year": int(r.model_year),
            "condition_grade": r.condition_grade,
            "odometer_km": int(r.odometer_km), "list_price_lakh": float(r.list_price_lakh),
            "market_price_lakh": float(r.market_price_lakh),
            "days_on_lot": int(r.days_on_lot), "forecast": round(float(r.forecast), 1),
            "best_practice_forecast": round(float(r.best_practice_forecast), 1),
            "flag": bool(r.flag), "holding_cost_per_day": round(float(r.holding_cost_per_day)),
            "cost_at_risk": round(float(r.cost_at_risk)),
            "remediated": bool((r.photo_count > r.init_photos) or (r.price_to_market_pct < r.init_ptm)),
            "levers": sorted(levers, key=lambda x: -x["days_vs_best_practice"]),
            "intrinsic": [{"factor": k, "shap_days": round(float(v), 1)} for k, v in intrinsic.head(3).items()],
            "features": {k: float(v) for k, v in Xl.loc[vid].items()},
            "shap_base_days": round(base, 1),
        })
    cars_df = pd.DataFrame(cars)
    flagged = cars_df[cars_df.flag].sort_values("cost_at_risk", ascending=False)

    store_view = []
    for sid, g in cars_df.groupby("store_id"):
        f = g[g.flag]
        lev = pd.Series(dtype=float)
        if len(f):
            lev = pd.DataFrame([x for l in f.levers for x in l]).groupby("lever").days_vs_best_practice.mean()
        store_view.append({
            "store_id": int(sid), "store": label[sid], "on_lot": int(len(g)), "flagged": int(len(f)),
            "flagged_share": round(len(f) / len(g) * 100, 0),
            "avg_days_on_lot": round(float(g.days_on_lot.mean()), 0),
            "main_lever": lev.idxmax() if len(lev) else None,
            "cost_at_risk": round(float(f.cost_at_risk.sum())),
        })

    imp = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES)
    imp = imp.rename({**LEVER_LABEL, **INTRINSIC_LABEL}).groupby(level=0).sum().sort_values(ascending=False)

    # Export JSON trees for browser what-if parity
    booster = model.get_booster()
    trees = [json.loads(t) for t in booster.get_dump(dump_format="json")]
    cfg = json.loads(booster.save_config())
    base_score = float(cfg["learner"]["learner_model_param"]["base_score"].strip("[]"))
    model_json = {"features": FEATURES, "base_score": base_score, "trees": trees}
    (ARTIFACTS / "dts_model.json").write_text(json.dumps(model_json, separators=(",", ":")))
    model.save_model(ARTIFACTS / "dts_xgb.json")

    def tree_predict(x):
        s = base_score
        for t in trees:
            n = t
            while "leaf" not in n:
                v = np.float32(x[FEATURES.index(n["split"])])
                nxt = n["yes"] if v < np.float32(n["split_condition"]) else n["no"]
                n = next(c for c in n["children"] if c["nodeid"] == nxt)
            s += n["leaf"]
        return s

    sample = Xl.iloc[:20]
    max_err = float(np.max(np.abs(np.array([tree_predict(row.values) for _, row in sample.iterrows()]) - model.predict(sample))))

    return {
        "model": {
            "mae_days": round(float(mae), 1),
            "naive_mae_days": round(float(naive_mae), 1),
            "train_cars": int(len(Xtr)),
            "test_cars": int(len(Xte)),
            "production_cars": int(len(Xs)),
            "tree_export_max_error": round(max_err, 5),
        },
        "best_practice": bp,
        "lot_summary": {
            "on_lot": int(len(lot)),
            "flagged": int(lot.flag.sum()),
            "avg_days_on_lot": round(float(lot.days_on_lot.mean()), 1),
            "median_days_to_sell": round(median_sold_dts, 1),
            "cost_at_risk": round(float(lot[lot.flag].cost_at_risk.sum())),
            "holding_cost_flagged_per_day": round(float(lot[lot.flag].holding_cost_per_day.sum())),
        },
        "importance_days": imp.round(2).to_dict(),
        "store_view": store_view,
        "flagged": flagged.head(60).to_dict(orient="records"),
    }


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ["model", "lot_summary", "importance_days"]}, indent=1))
    print(pd.DataFrame(r["store_view"]).sort_values("cost_at_risk", ascending=False).to_string(index=False))
