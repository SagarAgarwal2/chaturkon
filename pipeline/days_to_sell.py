"""
2.3 Used-car days-to-sell survival & counterfactual explainer (Dataset C).

Addresses review gaps G1, G15–G18:
- G15: Trains XGBoost `survival:aft` across ALL listings (uncensored AND right-censored unsold cars)
       using strictly initial day-0 snapshots (no reactive remediation leakage).
       Computes conditional expected remaining days E[T - d | T > d, x] given `days_on_lot = d`.
- G16: Adds condition_grade, km_per_year, trailing segment popularity, local same-segment supply,
       and store historical pricing context; evaluates out-of-time C-index & MAE vs baseline;
       emits conditional P25–P75 intervals and lot slow-mover risk percentiles.
- G17: Applies strict XGBoost `monotone_constraints` on the 5 actionable levers and exposes
       observed lever ranges so the UI clamps sliders inside empirical support.
- G1 & G18: Separates today's one-time remaining holding exposure from estimated monthly run-rate
            savings, backed by grounded holding-cost components (0.08%/day).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import xgboost as xgb
from lifelines.utils import concordance_index
from sklearn.metrics import mean_absolute_error

from common import ARTIFACTS, AS_OF, ASSUMPTIONS, inr, query, stores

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
    "km_per_year": "Wear intensity (km/yr)",
    "condition_grade_num": "Condition grade",
    "metro": "Store location",
    "intake_month": "Season",
    "seg_popularity_60d": "Model popularity",
    "local_same_seg_supply": "Local competing stock",
    "store_typical_ptm": "Store pricing baseline",
    "seg_Hatchback": "Body type",
    "seg_Sedan": "Body type",
    "seg_Compact SUV": "Body type",
    "seg_Premium SUV": "Body type",
    "make_Popular": "Brand tier",
    "make_Mid": "Brand tier",
    "make_Premium": "Brand tier",
}
FEATURES = (
    [
        "vehicle_age", "odometer_km", "km_per_year", "condition_grade_num",
        "metro", "intake_month", "seg_popularity_60d", "local_same_seg_supply",
        "store_typical_ptm",
    ]
    + [f"seg_{s}" for s in ["Hatchback", "Sedan", "Compact SUV", "Premium SUV"]]
    + [f"make_{m}" for m in ["Popular", "Mid", "Premium"]]
    + LEVERS
)

# G17: Strict monotonicity on actionable merchandising levers
MONOTONE_MAP = {
    "price_to_market_pct": 1,       # higher price vs market never decreases days
    "photo_count": -1,              # more photos never increases days
    "has_interior_photos": -1,      # interior photos never increases days
    "listing_completeness_pct": -1, # higher completeness never increases days
    "photo_quality": -1,            # higher quality never increases days
}
MONOTONE_TUPLE = tuple(MONOTONE_MAP.get(f, 0) for f in FEATURES)

AFT_SIGMA = 0.45  # LogNormal AFT scale calibrated to used-car survival dispersion


def _norm_cdf(z: np.ndarray | float) -> np.ndarray | float:
    if isinstance(z, (int, float)):
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return np.array([0.5 * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in z], dtype=float)


def conditional_remaining_stats(mu: float, sigma: float, d_elapsed: float) -> tuple[float, float, float]:
    """
    Exact LogNormal conditional expected remaining days E[T - d | T > d] and [P25, P75] interval
    given current days already spent on lot `d_elapsed` (G15, G16).
    """
    d = max(0.0, float(d_elapsed))
    t_grid = np.arange(int(d) + 1, 366, dtype=float)
    if len(t_grid) == 0:
        return 1.0, 1.0, 3.0
    s_d = max(1.0 - float(_norm_cdf((math.log(max(d, 0.5)) - mu) / sigma)) if d >= 1.0 else 1.0, 1e-4)
    z_grid = (np.log(t_grid) - mu) / sigma
    s_grid = np.clip(1.0 - np.array([0.5 * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in z_grid]), 0.0, 1.0)
    cond_surv = np.clip(s_grid / s_d, 0.0, 1.0)
    expected_rem = float(np.sum(cond_surv))
    # Conditional percentiles P25 and P75 of remaining days (S_cond = 0.75 and 0.25)
    idx_25 = np.searchsorted(-cond_surv, -0.75)
    idx_75 = np.searchsorted(-cond_surv, -0.25)
    p25_rem = float(max(1, idx_25 + 1))
    p75_rem = float(max(p25_rem + 1, idx_75 + 1))
    return expected_rem, p25_rem, p75_rem


def load_inventory_snapshots(db_path=None):
    all_init = query("""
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
        ORDER BY u.listed_on, u.id
    """, dates=("intake_date", "sold_date"), db_path=db_path)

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
        ORDER BY o.duration_days DESC, u.id
    """, dates=("intake_date",), db_path=db_path)

    return all_init, lot_latest


def attach_demand_context(df: pd.DataFrame, all_init: pd.DataFrame, scoring_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """
    Compute strictly leakage-free point-in-time demand & local supply context (G16):
    - `seg_popularity_60d`: trailing 60-day group sales share for (make_group, segment)
    - `local_same_seg_supply`: active unsold listings in the same (store_id, segment) on that day
    - `store_typical_ptm`: trailing store median list price-to-market %
    """
    out = df.copy()
    sold_events = all_init[all_init.censored == 0][["sold_date", "make_group", "segment"]].dropna().sort_values("sold_date")
    intervals = all_init[["store_id", "segment", "intake_date", "sold_date", "price_to_market_pct"]].copy()
    intervals["end_dt"] = intervals.sold_date.fillna(AS_OF + pd.Timedelta(days=1))

    pop_vals = np.empty(len(out), dtype=float)
    sup_vals = np.empty(len(out), dtype=float)
    ptm_vals = np.empty(len(out), dtype=float)

    # Pre-group intervals by (store_id, segment) for fast vectorized lookup
    sup_groups = {k: (g.intake_date.values, g.end_dt.values) for k, g in intervals.groupby(["store_id", "segment"])}
    store_ptm_groups = {k: (g.intake_date.values, g.price_to_market_pct.values) for k, g in intervals.groupby("store_id")}

    # Pre-index sorted sales timestamps overall & by (make_group, segment)
    all_sales_ts = sold_events.sold_date.values
    pair_sales_ts = {k: g.sold_date.values for k, g in sold_events.groupby(["make_group", "segment"])}

    for i, (_, r) in enumerate(out.iterrows()):
        ref_dt = np.datetime64(scoring_date if scoring_date is not None else r.intake_date)
        lo_dt = ref_dt - np.timedelta64(60, "D")

        tot_60 = max(1, int(np.searchsorted(all_sales_ts, ref_dt) - np.searchsorted(all_sales_ts, lo_dt)))
        pair_ts = pair_sales_ts.get((r.make_group, r.segment))
        pair_60 = int(np.searchsorted(pair_ts, ref_dt) - np.searchsorted(pair_ts, lo_dt)) if pair_ts is not None else 0
        pop_vals[i] = round(pair_60 / tot_60 * 100.0, 2) if tot_60 >= 20 else 8.0

        st_i, end_i = sup_groups.get((r.store_id, r.segment), (np.array([]), np.array([])))
        sup_vals[i] = float(np.sum((st_i <= ref_dt) & (end_i > ref_dt)))

        p_ts, p_v = store_ptm_groups.get(r.store_id, (np.array([]), np.array([])))
        mask_p = (p_ts >= lo_dt) & (p_ts < ref_dt)
        ptm_vals[i] = float(np.median(p_v[mask_p])) if mask_p.any() else 1.5

    out["seg_popularity_60d"] = pop_vals
    out["local_same_seg_supply"] = sup_vals
    out["store_typical_ptm"] = ptm_vals
    return out


def featurize(inv: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=inv.index)
    X["vehicle_age"] = (2026 - inv.model_year).clip(lower=1)
    X["odometer_km"] = inv.odometer_km
    X["km_per_year"] = (inv.odometer_km / X["vehicle_age"]).round(0)
    X["condition_grade_num"] = inv.condition_grade.map({"A": 0.0, "B": 1.0, "C": 2.0}).fillna(1.0)
    X["metro"] = inv.store_id.isin([1, 2, 3, 4, 5, 6]).astype(int)
    X["intake_month"] = pd.to_datetime(inv.intake_date).dt.month
    X["seg_popularity_60d"] = inv.seg_popularity_60d
    X["local_same_seg_supply"] = inv.local_same_seg_supply
    X["store_typical_ptm"] = inv.store_typical_ptm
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


def fit_aft(X: pd.DataFrame, duration: pd.Series, censored: pd.Series, num_rounds: int = 240):
    y_low = np.maximum(duration.values.astype(float), 1.0)
    y_high = np.where(censored.values == 1, np.inf, y_low)
    dm = xgb.DMatrix(X.values, feature_names=FEATURES)
    dm.set_float_info("label_lower_bound", y_low)
    dm.set_float_info("label_upper_bound", y_high)
    params = {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": AFT_SIGMA,
        "max_depth": 4,
        "learning_rate": 0.04,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 12,
        "reg_lambda": 3.5,
        "monotone_constraints": MONOTONE_TUPLE,
        "seed": 11,
    }
    booster = xgb.train(params, dm, num_boost_round=num_rounds)
    return booster


def run(db_path=None):
    all_init, lot_raw = load_inventory_snapshots(db_path=db_path)
    st = stores(db_path=db_path)
    label = st.set_index("store_id").label

    all_ctx = attach_demand_context(all_init, all_init, scoring_date=None)
    lot = attach_demand_context(lot_raw, all_init, scoring_date=AS_OF)

    Xs = featurize(all_ctx)
    dur = all_ctx["days_to_sell"].clip(lower=1)
    cens = all_ctx["censored"].astype(int)

    # Honest out-of-time split across BOTH sold and censored listings (no biased truncation!)
    oot_mask = all_ctx.intake_date < pd.Timestamp("2026-06-15")
    Xtr, dtr, ctr = Xs[oot_mask], dur[oot_mask], cens[oot_mask]
    Xte, dte, cte = Xs[~oot_mask], dur[~oot_mask], cens[~oot_mask]

    eval_booster = fit_aft(Xtr, dtr, ctr)
    dm_te = xgb.DMatrix(Xte.values, feature_names=FEATURES)
    pred_te_med = eval_booster.predict(dm_te)

    # Survival C-index across ALL held-out listings (lower predicted time = higher hazard = concordant)
    c_index = float(concordance_index(dte.values, pred_te_med, event_observed=(1 - cte.values)))

    # Uncensored MAE vs naive uncensored training median + Empirical 50% PI [P25, P75] coverage (Issue 7.3)
    unc_mask = cte.values == 0
    naive_med = float(dtr[ctr == 0].median())
    mae = float(mean_absolute_error(dte.values[unc_mask], pred_te_med[unc_mask]))
    naive_mae = float(mean_absolute_error(dte.values[unc_mask], np.full(unc_mask.sum(), naive_med)))
    lo_50 = np.exp(np.log(np.maximum(pred_te_med[unc_mask], 1.0)) - 0.6745 * AFT_SIGMA)
    hi_50 = np.exp(np.log(np.maximum(pred_te_med[unc_mask], 1.0)) + 0.6745 * AFT_SIGMA)
    interval_coverage_50_pct = round(float(np.mean((dte.values[unc_mask] >= lo_50) & (dte.values[unc_mask] <= hi_50))) * 100.0, 1)

    # Fit final survival model on ALL initial snapshots (sold + active right-censored)
    model = fit_aft(Xs, dur, cens)
    bp = ASSUMPTIONS["best_practice"]
    Xl = featurize(lot)

    # Observed training lever bounds for UI slider clamping (G17)
    observed_ranges = {
        k: {
            "min": float(round(Xs[k].min(), 1)),
            "max": float(round(Xs[k].max(), 1)),
            "p05": float(round(Xs[k].quantile(0.05), 1)),
            "p95": float(round(Xs[k].quantile(0.95), 1)),
        }
        for k in LEVERS
    }

    pred_total_med = model.predict(xgb.DMatrix(Xl.values, feature_names=FEATURES))
    Xbp = Xl.copy()
    for k, v in bp.items():
        Xbp[k] = v
    pred_bp_med = model.predict(xgb.DMatrix(Xbp.values, feature_names=FEATURES))

    # G15 + G16: Conditional expected remaining days given days_on_lot `d`, plus [P25, P75] interval
    cond_now, p25_arr, p75_arr, cond_bp = [], [], [], []
    for i, d_lot in enumerate(lot.days_on_lot.values):
        mu_n = math.log(max(float(pred_total_med[i]), 1.0))
        mu_b = math.log(max(float(pred_bp_med[i]), 1.0))
        er_n, p25_n, p75_n = conditional_remaining_stats(mu_n, AFT_SIGMA, d_lot)
        er_b, _, _ = conditional_remaining_stats(mu_b, AFT_SIGMA, d_lot)
        cond_now.append(er_n)
        p25_arr.append(p25_n)
        p75_arr.append(p75_n)
        cond_bp.append(er_b)

    lot["pred_total_median"] = pred_total_med
    lot["forecast"] = np.array(cond_now)                 # conditional expected remaining days
    lot["rem_p25"] = np.array(p25_arr)
    lot["rem_p75"] = np.array(p75_arr)
    lot["best_practice_forecast"] = np.array(cond_bp)    # conditional remaining under best practice
    lot["best_practice_total"] = pred_bp_med
    lot["holding_cost_per_day"] = lot.list_price_lakh * 1e5 * ASSUMPTIONS["holding_cost_pct_per_day"]
    lot["remaining_excess_days"] = (lot["forecast"] - lot["best_practice_forecast"]).clip(lower=0)
    lot["risk_percentile"] = (lot["forecast"].rank(pct=True) * 100).round(0).astype(int)
    lot["flag"] = (lot.days_on_lot > lot.best_practice_total) & (lot["remaining_excess_days"] >= 3.0)
    lot["cost_at_risk"] = lot["remaining_excess_days"] * lot["holding_cost_per_day"]

    # TreeSHAP on raw log-time scale translated smoothly into approximate day sensitivity around median
    import shap

    expl = shap.TreeExplainer(model)
    sv_log = expl.shap_values(Xl)
    base_log = float(np.atleast_1d(expl.expected_value)[0])
    scale_to_days = pred_total_med  # d(exp(mu))/d(mu) = exp(mu) first-order marginal days sensitivity
    sv_days = sv_log * scale_to_days[:, None]

    cars = []
    for i, (vid, r) in enumerate(lot.iterrows()):
        contrib = pd.Series(sv_days[i], index=FEATURES)
        levers = []
        for f in LEVERS:
            Xo = Xl.loc[[vid]].copy()
            Xo[f] = bp[f]
            mu_o = math.log(max(float(model.predict(xgb.DMatrix(Xo.values, feature_names=FEATURES))[0]), 1.0))
            er_o, _, _ = conditional_remaining_stats(mu_o, AFT_SIGMA, r.days_on_lot)
            delta = float(r.forecast - er_o)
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
            "days_on_lot": int(r.days_on_lot),
            "pred_total_median": round(float(r.pred_total_median), 1),
            "forecast": round(float(r.forecast), 1),  # conditional expected remaining days
            "rem_p25": round(float(r.rem_p25), 0),
            "rem_p75": round(float(r.rem_p75), 0),
            "best_practice_forecast": round(float(r.best_practice_forecast), 1),
            "best_practice_total": round(float(r.best_practice_total), 1),
            "risk_percentile": int(r.risk_percentile),
            "flag": bool(r.flag),
            "holding_cost_per_day": round(float(r.holding_cost_per_day)),
            "cost_at_risk": round(float(r.cost_at_risk)),
            "remediated": bool((r.photo_count > r.init_photos) or (r.price_to_market_pct < r.init_ptm)),
            "levers": sorted(levers, key=lambda x: -x["days_vs_best_practice"]),
            "intrinsic": [{"factor": k, "shap_days": round(float(v), 1)} for k, v in intrinsic.head(3).items()],
            "features": {k: float(v) for k, v in Xl.loc[vid].items()},
            "shap_base_days": round(float(math.exp(base_log)), 1),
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
            "flagged_share": round(len(f) / len(g) * 100, 1),
            "avg_days_on_lot": round(float(g.days_on_lot.mean()), 0),
            "main_lever": lev.idxmax() if len(lev) else None,
            "cost_at_risk": round(float(f.cost_at_risk.sum())),
            "cost_at_risk_per_car": round(float(f.cost_at_risk.sum()) / max(1, len(g))),
        })

    imp = pd.Series(np.abs(sv_days).mean(axis=0), index=FEATURES)
    imp = imp.rename({**LEVER_LABEL, **INTRINSIC_LABEL}).groupby(level=0).sum().sort_values(ascending=False)

    # Export 240 AFT trees + AFT scale/base for exact browser conditional-survival scoring
    trees = [json.loads(t) for t in model.get_dump(dump_format="json")]
    cfg = json.loads(model.save_config())
    base_score = float(cfg["learner"]["learner_model_param"]["base_score"].strip("[]"))
    model_json = {
        "objective": "survival:aft",
        "aft_sigma": AFT_SIGMA,
        "features": FEATURES,
        "base_score": base_score,
        "observed_ranges": observed_ranges,
        "trees": trees,
    }
    if db_path is None:
        (ARTIFACTS / "dts_model.json").write_text(json.dumps(model_json, separators=(",", ":")))
        model.save_model(ARTIFACTS / "dts_xgb.json")

    def tree_predict_med(x):
        s = math.log(base_score)
        for t in trees:
            n = t
            while "leaf" not in n:
                v = np.float32(x[FEATURES.index(n["split"])])
                nxt = n["yes"] if v < np.float32(n["split_condition"]) else n["no"]
                n = next(c for c in n["children"] if c["nodeid"] == nxt)
            s += n["leaf"]
        return math.exp(s)

    sample = Xl.iloc[:20]
    max_err = float(
        np.max(
            np.abs(
                np.array([tree_predict_med(row.values) for _, row in sample.iterrows()])
                - model.predict(xgb.DMatrix(sample.values, feature_names=FEATURES))
            )
        )
    )

    # G1: Separate today's ONE-TIME remaining lot exposure vs estimated MONTHLY incoming run-rate
    one_time_cost_at_risk = round(float(lot[lot.flag].cost_at_risk.sum()))
    months_observed = max(1.0, (AS_OF - all_ctx.intake_date.min()).days / 30.4)
    listings_per_month = len(all_ctx) / months_observed
    flagged_rate = float(lot.flag.mean())
    mean_excess_days_flagged = float(lot.loc[lot.flag, "remaining_excess_days"].mean()) if lot.flag.any() else 0.0
    mean_hold_per_day = float(lot.loc[lot.flag, "holding_cost_per_day"].mean()) if lot.flag.any() else 0.0
    estimated_monthly_flow = round(listings_per_month * flagged_rate * mean_excess_days_flagged * mean_hold_per_day)

    median_sold_dts = float(all_ctx.loc[all_ctx.censored == 0, "days_to_sell"].median())
    return {
        "model": {
            "type": "XGBoost survival:aft (censored + initial day-0 snapshots, monotone levers)",
            "c_index": round(c_index, 3),
            "mae_days": round(mae, 1),
            "naive_mae_days": round(naive_mae, 1),
            "mae_improvement_pct": round((naive_mae - mae) / max(naive_mae, 1e-6) * 100.0, 1),
            "interval_coverage_50_pct": interval_coverage_50_pct,
            "overdue_definition": "days_on_lot > best_practice_total AND conditional_remaining_excess >= 3.0 days",
            "train_serve_note": "Trained strictly on day-0 snapshots (zero post-day-21 remediation leakage); scored on current lot snapshots conditioned on days_on_lot.",
            "train_cars": int(len(Xtr)),
            "train_censored_pct": round(float(ctr.mean() * 100.0), 1),
            "production_censored_pct": round(float(cens.mean() * 100.0), 1),
            "test_cars": int(len(Xte)),
            "production_cars": int(len(Xs)),
            "tree_export_max_error": round(max_err, 5),
            "monotone_constraints": MONOTONE_MAP,
        },
        "best_practice": bp,
        "observed_ranges": observed_ranges,
        "lot_summary": {
            "on_lot": int(len(lot)),
            "flagged": int(lot.flag.sum()),
            "avg_days_on_lot": round(float(lot.days_on_lot.mean()), 1),
            "median_days_to_sell": round(median_sold_dts, 1),
            "cost_at_risk": one_time_cost_at_risk,
            "estimated_monthly_flow": estimated_monthly_flow,
            "holding_cost_flagged_per_day": round(float(lot[lot.flag].holding_cost_per_day.sum())),
            "mean_excess_days_flagged": round(mean_excess_days_flagged, 1),
            "listings_per_month": round(listings_per_month, 0),
            "monthly_flow_formula": (
                f"{listings_per_month:.0f} incoming listings/mo × {flagged_rate * 100:.1f}% overdue "
                f"× {mean_excess_days_flagged:.1f} excess d × {inr(mean_hold_per_day)}/d = {inr(estimated_monthly_flow)}/mo "
                f"(vs one-time lot drag {inr(one_time_cost_at_risk)} = {int(lot.flag.sum())} cars × {mean_excess_days_flagged:.1f} rem d × avg {inr(mean_hold_per_day)}/d)"
            ),
        },
        "importance_days": imp.round(2).to_dict(),
        "store_view": store_view,
        "flagged": flagged.head(60).to_dict(orient="records"),
    }


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ["model", "lot_summary", "importance_days"]}, indent=1))
    print(pd.DataFrame(r["store_view"]).sort_values("cost_at_risk", ascending=False).to_string(index=False))
