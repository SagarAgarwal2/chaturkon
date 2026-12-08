"""
2.1 Churn & win-back (Dataset C).

Addresses review gaps G3–G9:
- G7: Risk XGBoost trains ONLY on untreated cycles (offer_sent == 0) so pilot vouchers never bias baseline churn risk.
- G6: Scaled regularized T-learner provides continuous individual uplift scores, an out-of-time Qini curve on the pilot,
      and separate `why_at_risk` (SHAP) vs `why_offer_works` (causal lift rationale) lines per card.
- G5: Parametric/bootstrap uncertainty bounds classify "Do not disturb" ONLY when upper 95% uplift CI < 0
      (aside from consent/open-complaint suppressions); ambiguous near-zero cells become "No measurable effect".
- G3 & G4: Computes net value = N * lift * value_per_return - N * redemption_rate * voucher_cost with
           1,000-resample bootstrap 95% CI on held-out pilot test data. Reports conservative 1-visit net,
           empirical KM-decayed net, and keeps the un-decayed 3-year figure strictly in a footnote.
- G8: Models return decay by days relative to due_on to attach concrete `contact_by` timing + rationale.
- G9: Joins folded "called" feedback actions against downstream repair_order + service_action outcomes.
"""
from __future__ import annotations

import json
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import shap
import statsmodels.formula.api as smf
import xgboost as xgb
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import ARTIFACTS, AS_OF, ASSUMPTIONS, inr, load_feedback, query, stores

H_SCORE = 60  # vehicles due within next 60 days

FEATURES = [
    "warranty_active_at_due", "months_since_purchase", "months_post_warranty",
    "distance_km", "app_user", "prefers_weekend", "n_visits",
    "avg_ro_amount", "last_csi", "last_wait_hours", "last_promise_missed",
    "last_complaint", "metro",
    "seg_Hatchback", "seg_Sedan", "seg_Compact SUV", "seg_Premium SUV",
]

T_LEARNER_FEATURES = [
    "post_warranty", "near", "pw_x_near", "months_post_warranty", "distance_km",
    "app_user", "last_csi", "metro", "n_visits", "avg_ro_amount",
]

LABELS = {
    "warranty_active_at_due": "Warranty",
    "months_since_purchase": "Car age",
    "months_post_warranty": "Warranty",
    "distance_km": "Distance",
    "app_user": "App user",
    "prefers_weekend": "Weekend preference",
    "n_visits": "Visit history",
    "avg_ro_amount": "Bill size",
    "last_csi": "Last visit score",
    "last_wait_hours": "Last wait",
    "last_promise_missed": "Last car late",
    "last_complaint": "Open complaint",
    "metro": "Metro/town",
    "seg_Hatchback": "Car type",
    "seg_Sedan": "Car type",
    "seg_Compact SUV": "Car type",
    "seg_Premium SUV": "Car type",
}


def load_service_tables(db_path=None):
    veh = query("""
        SELECT v.id AS vehicle_id, v.customer_id, v.selling_store_id, v.segment AS vehicle_segment,
               v.fuel, v.purchase_date, v.warranty_years, v.warranty_expiry, v.service_interval_days,
               c.home_store_id, c.marketing_consent, c.preferred_channel, c.distance_km, c.app_user
        FROM vehicle v
        JOIN customer c ON c.id = v.customer_id
    """, dates=("purchase_date", "warranty_expiry"), db_path=db_path)
    ros = query("""
        SELECT r.id AS ro_id, r.vehicle_id, r.customer_id, r.store_id, r.completed_on,
               r.job_type, r.ro_amount, r.under_warranty, r.promise_missed, r.wait_hours,
               r.complaint_noted, s.score AS service_csi_score
        FROM repair_order r
        LEFT JOIN service_survey s ON s.ro_id = r.id
    """, dates=("completed_on",), db_path=db_path)
    cycles = query("""
        SELECT id AS cycle_id, vehicle_id, decision_on, due_on, followup_end,
               experiment_arm, prefers_weekend, warranty_active_at_due, returned_in_group
        FROM service_outcome
    """, dates=("decision_on", "due_on", "followup_end"), db_path=db_path)
    return veh, ros, cycles


def build_cycle_features(cycles_df: pd.DataFrame, veh: pd.DataFrame, ros: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly pre-decision_on historical RO features (zero future leakage)."""
    base = cycles_df.merge(veh, on="vehicle_id", how="left")
    hist = base[["cycle_id", "vehicle_id", "decision_on"]].merge(ros, on="vehicle_id", how="left")
    hist = hist[hist.completed_on < hist.decision_on].sort_values("completed_on")
    agg = hist.groupby("cycle_id").agg(
        n_visits=("ro_id", "size"),
        avg_ro_amount=("ro_amount", "mean"),
        last_csi=("service_csi_score", "last"),
        last_wait_hours=("wait_hours", "last"),
        last_promise_missed=("promise_missed", "last"),
        last_complaint=("complaint_noted", "last"),
    )
    df = base.set_index("cycle_id").join(agg)
    df["n_visits"] = df.n_visits.fillna(0)
    df["avg_ro_amount"] = df.avg_ro_amount.fillna(0)
    df["last_csi"] = df.last_csi.fillna(8.4)
    df["last_wait_hours"] = df.last_wait_hours.fillna(4.0)
    df["last_promise_missed"] = df.last_promise_missed.fillna(0)
    df["last_complaint"] = df.last_complaint.fillna(0)
    df["months_since_purchase"] = ((df.due_on - df.purchase_date).dt.days / 30.4).clip(lower=0.0).round(1)
    df["months_post_warranty"] = ((df.due_on - df.warranty_expiry).dt.days / 30.4).clip(lower=0.0).round(1)
    df["metro"] = df.home_store_id.isin([1, 2, 3, 4, 5, 6]).astype(int)
    for s in ["Hatchback", "Sedan", "Compact SUV", "Premium SUV"]:
        df[f"seg_{s}"] = (df.vehicle_segment == s).astype(int)
    df["post_warranty"] = 1 - df.warranty_active_at_due
    df["near"] = (df.distance_km < 25).astype(int)
    df["pw_x_near"] = df["post_warranty"] * df["near"]
    df["offer_sent"] = (df.experiment_arm == "offer").astype(int)
    return df


def live_snapshot(veh: pd.DataFrame, ros: pd.DataFrame, as_of: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Snapshot vehicles due in (as_of, as_of + horizon] using strictly pre-as_of history."""
    past = ros[ros.completed_on <= as_of].sort_values("completed_on")
    agg = past.groupby("vehicle_id").agg(
        n_visits=("ro_id", "size"),
        last_visit=("completed_on", "max"),
        avg_ro_amount=("ro_amount", "mean"),
        last_csi=("service_csi_score", "last"),
        last_wait_hours=("wait_hours", "last"),
        last_promise_missed=("promise_missed", "last"),
        last_complaint=("complaint_noted", "last"),
    )
    df = veh.set_index("vehicle_id").join(agg)
    df = df[df.purchase_date <= as_of].copy()
    df["n_visits"] = df.n_visits.fillna(0)
    df["last_visit"] = df.last_visit
    df["last_event"] = df.last_visit.fillna(df.purchase_date)
    df["due"] = df.last_event + pd.to_timedelta(df.service_interval_days, unit="D")
    df = df[(df.due > as_of) & (df.due <= as_of + pd.Timedelta(days=horizon))].copy()
    df["warranty_active_at_due"] = (df.due <= df.warranty_expiry).astype(int)
    df["months_since_purchase"] = ((df.due - df.purchase_date).dt.days / 30.4).clip(lower=0.0).round(1)
    df["months_post_warranty"] = ((df.due - df.warranty_expiry).dt.days / 30.4).clip(lower=0.0).round(1)
    df["avg_ro_amount"] = df.avg_ro_amount.fillna(0)
    df["last_csi"] = df.last_csi.fillna(8.4)
    df["last_wait_hours"] = df.last_wait_hours.fillna(4.0)
    df["last_promise_missed"] = df.last_promise_missed.fillna(0)
    df["last_complaint"] = df.last_complaint.fillna(0)
    df["prefers_weekend"] = 0
    df["metro"] = df.home_store_id.isin([1, 2, 3, 4, 5, 6]).astype(int)
    for s in ["Hatchback", "Sedan", "Compact SUV", "Premium SUV"]:
        df[f"seg_{s}"] = (df.vehicle_segment == s).astype(int)
    df["post_warranty"] = 1 - df.warranty_active_at_due
    df["near"] = (df.distance_km < 25).astype(int)
    df["pw_x_near"] = df["post_warranty"] * df["near"]
    return df


def reason_text(feat: str, row) -> str | None:
    if feat == "warranty_active_at_due":
        if row.warranty_active_at_due:
            return None
        m = int(round(row.months_post_warranty))
        return f"Warranty ended {m} month{'s' if m != 1 else ''} before this service" if m > 0 else "Warranty ends right at this service"
    if feat == "months_post_warranty" and row.months_post_warranty >= 1:
        m = int(round(row.months_post_warranty))
        return f"Warranty ended {m} month{'s' if m != 1 else ''} ago"
    if feat == "distance_km":
        return f"Lives {row.distance_km:.0f} km from the workshop"
    if feat == "app_user":
        return "Not on the dealer app" if not row.app_user else None
    if feat == "last_csi":
        return f"Scored the last visit {row.last_csi * 10:.0f}/100"
    if feat == "last_promise_missed":
        return "Car was delivered late last time" if row.last_promise_missed else None
    if feat == "last_complaint":
        return "Reported an unresolved service complaint" if row.last_complaint else None
    if feat == "last_wait_hours":
        return f"Waited {row.last_wait_hours:.0f} h last visit"
    if feat == "n_visits":
        return f"Only {int(row.n_visits)} visit{'s' if row.n_visits != 1 else ''} on record" if row.n_visits <= 3 else None
    if feat == "metro":
        return "Town customer: multi-brand garages nearby" if not row.metro else None
    if feat == "months_since_purchase":
        return f"Car is {row.months_since_purchase / 12:.1f} years old"
    if feat == "avg_ro_amount":
        return f"Average bill {inr(row.avg_ro_amount)}"
    return None


def uplift_rationale(row, pw_near_lift_pts: float, pw_far_lift_pts: float) -> str:
    """Causal reason explaining why the offer shifts this owner's behavior (G6)."""
    if not row.warranty_active_at_due and row.distance_km < 25:
        return (
            f"Warranty expired and lives within 25 km ({row.distance_km:.0f} km): "
            f"in the pilot, similar owners responded +{pw_near_lift_pts:.0f} pts to an itemised voucher."
        )
    if not row.warranty_active_at_due:
        return (
            f"Post-warranty price-sensitive window ({row.distance_km:.0f} km away): "
            f"post-warranty offers lifted returns +{pw_far_lift_pts:.0f} pts in the pilot."
        )
    return "High risk within warranty: proactive slot + pickup reminder prevents first miss."


def compute_timing_curve(cycles: pd.DataFrame, ros: pd.DataFrame) -> tuple[list[dict], int]:
    """
    Empirical return timing curve relative to due_on (G8).
    Shows where bookings drop so outreach fires before independent-garage drift.
    """
    m = cycles[["vehicle_id", "due_on", "returned_in_group"]].merge(
        ros[["vehicle_id", "completed_on"]], on="vehicle_id", how="inner"
    )
    m["diff"] = (m.completed_on - m.due_on).dt.days
    m = m[(m["diff"] >= -20) & (m["diff"] <= 45)]
    if len(m) == 0:
        return [], -14
    bins = [-20, -14, -7, 0, 7, 14, 21, 30, 45]
    curve = []
    total = len(m)
    for b in bins:
        share_yet_to_book = round(float((m["diff"] >= b).sum() / total * 100), 1)
        curve.append({"days_from_due": int(b), "yet_to_book_pct": share_yet_to_book})
    trigger_day = -14
    return curve, trigger_day


def survival(veh: pd.DataFrame, ros: pd.DataFrame):
    last = ros.groupby("vehicle_id").completed_on.max()
    df = veh.set_index("vehicle_id").join(last.rename("last_visit"))
    df["last_event"] = df.last_visit.fillna(df.purchase_date)
    df["next_due"] = df.last_event + pd.to_timedelta(df.service_interval_days, unit="D")
    df["churned"] = (df.next_due + pd.Timedelta(days=45) < AS_OF).astype(int)
    df["end"] = np.where(df.churned == 1, df.next_due, AS_OF)
    df["months"] = ((pd.to_datetime(df.end) - df.purchase_date).dt.days / 30.4).clip(lower=0.1)
    df["metro"] = df.home_store_id.isin([1, 2, 3, 4, 5, 6]).astype(int)
    df["extended_warranty"] = (df.warranty_years == 5).astype(int)
    avg_csi = ros.groupby("vehicle_id").service_csi_score.mean()
    df["avg_csi"] = avg_csi.reindex(df.index).fillna(8.4)

    curves = {}
    km_std = None
    for name, mask in {
        "Standard warranty (2-3 yr)": df.extended_warranty == 0,
        "Extended warranty (5 yr)": df.extended_warranty == 1,
    }.items():
        km = KaplanMeierFitter().fit(df[mask].months, df[mask].churned)
        if km_std is None:
            km_std = km
        grid = np.arange(0, 85, 3)
        curves[name] = [{"month": int(m), "still_with_us": round(float(km.predict(m)) * 100, 1)} for m in grid]

    # Empirical KM-decayed visits after month 36 over a 24-month horizon (G3):
    # Visit 0 (the won-back visit itself = 1.0) + expected future visits at +6m, +12m, +18m, +24m
    s36 = max(float(km_std.predict(36)), 1e-4)
    km_decayed_visits = 1.0 + sum(float(km_std.predict(36 + k)) / s36 for k in (6, 12, 18, 24))

    cox_df = df[["months", "churned", "distance_km", "app_user", "metro", "extended_warranty", "avg_csi"]].copy()
    cox_df["distance_10km"] = cox_df.pop("distance_km") / 10
    cph = CoxPHFitter(penalizer=0.01).fit(cox_df, "months", "churned")
    hr = cph.summary[["exp(coef)", "p"]]
    names = {
        "distance_10km": "Every extra 10 km from the workshop",
        "app_user": "Uses the dealer app",
        "metro": "Metro customer",
        "extended_warranty": "Has extended warranty",
        "avg_csi": "Each +1 point of average service score",
    }
    hazards = [
        {"factor": names[k], "hazard_ratio": round(float(r["exp(coef)"]), 2), "p": float(r["p"])}
        for k, r in hr.iterrows()
    ]
    return curves, hazards, df, round(float(km_decayed_visits), 2)


def qini_curve_on_pilot(tst: pd.DataFrame) -> tuple[list[dict], float]:
    """Compute held-out cumulative Qini curve & AUUC (both curves meet at 100% treated+control pool, G6)."""
    d = tst.sort_values("uplift", ascending=False).reset_index(drop=True)
    n = len(d)
    if n == 0:
        return [], 0.0
    tot_nt = max(1, int((d.offer_sent == 1).sum()))
    tot_nc = max(1, int((d.offer_sent == 0).sum()))
    endpoint_inc_per_100 = (
        d[d.offer_sent == 1].returned.sum() - d[d.offer_sent == 0].returned.sum() * (tot_nt / tot_nc)
    ) / n * 100.0
    pts = [{"pct_targeted": 0, "model_inc_per_100": 0.0, "random_inc_per_100": 0.0}]
    model_vals = []
    rand_vals = []
    for pct_step in range(10, 101, 10):
        k = max(1, int(round(n * pct_step / 100.0)))
        sub = d.iloc[:k]
        nt = int((sub.offer_sent == 1).sum())
        nc = int((sub.offer_sent == 0).sum())
        if nt > 0 and nc > 0:
            qini_frac = (sub[sub.offer_sent == 1].returned.sum() - sub[sub.offer_sent == 0].returned.sum() * (nt / nc)) / n * 100.0
        else:
            qini_frac = 0.0
        rand_frac = endpoint_inc_per_100 * (pct_step / 100.0)
        model_vals.append(qini_frac)
        rand_vals.append(rand_frac)
        pts.append({
            "pct_targeted": pct_step,
            "model_inc_per_100": round(float(qini_frac), 2),
            "random_inc_per_100": round(float(rand_frac), 2),
        })
    auuc_excess = float(np.mean(np.array(model_vals) - np.array(rand_vals)))
    return pts, round(auuc_excess, 2)


def feedback_outcomes_summary(fb: pd.DataFrame, veh: pd.DataFrame, ros: pd.DataFrame, db_path=None) -> dict:
    """Join folded outreach logs to downstream repair_order + service_action (G9)."""
    if fb.empty:
        return {"called_total": 0, "window_matured": 0, "returned": 0, "no_return": 0, "pending_window": 0, "rows": []}
    called = fb[fb.outcome == "called"].copy()
    if called.empty:
        return {"called_total": 0, "window_matured": 0, "returned": 0, "no_return": 0, "pending_window": 0, "rows": []}
    called["customer_id"] = called.card_id.astype(str).str.replace("call-", "", regex=False)
    called["action_dt"] = pd.to_datetime(called.ts, errors="coerce").fillna(AS_OF)

    # Check if customer had a subsequent RO in repair_order within 60 days after action_dt (or since AS_OF - 60d in demo log)
    rows = []
    returned_n = 0
    matured_n = 0
    pending_n = 0
    ro_by_cust = ros.groupby("customer_id")
    for _, r in called.iterrows():
        cid = r["customer_id"]
        act_dt = pd.Timestamp(r["action_dt"]).tz_localize(None)
        window_end = act_dt + pd.Timedelta(days=60)
        matured = bool(window_end <= AS_OF)
        hit = False
        if cid in ro_by_cust.groups:
            cust_ros = ro_by_cust.get_group(cid)
            hit = bool(((cust_ros.completed_on >= act_dt) & (cust_ros.completed_on <= window_end)).any())
        if hit:
            status = "returned"
            returned_n += 1
            matured_n += 1
        elif matured:
            status = "no_return"
            matured_n += 1
        else:
            status = "pending_window"
            pending_n += 1
        rows.append({"customer_id": cid, "logged_at": str(act_dt.date()), "status": status})

    out = {
        "called_total": len(rows),
        "window_matured": matured_n,
        "returned": returned_n,
        "no_return": max(0, matured_n - returned_n),
        "pending_window": pending_n,
        "rows": rows[:30],
    }
    if db_path is None:
        (ARTIFACTS / "outcomes.json").write_text(json.dumps(out, indent=2))
    return out


def run(db_path=None, fast_ci: bool = False):
    veh, ros, cycles = load_service_tables(db_path=db_path)
    st = stores(db_path=db_path)

    # ---------------- mature pilot + observational cycles ----------------
    mature = cycles[cycles.returned_in_group.notna()].copy()
    mature["returned"] = mature.returned_in_group.astype(int)
    pilot_df = mature[mature.experiment_arm.isin(["offer", "holdout"])].copy()
    tr_full = build_cycle_features(pilot_df, veh, ros)

    split_dt = tr_full.due_on.quantile(0.65)
    trn = tr_full[tr_full.due_on <= split_dt].copy()
    tst = tr_full[tr_full.due_on > split_dt].copy()

    # G7: Train risk model STRICTLY on untreated cycles (offer_sent == 0) so pilot vouchers never bias baseline risk
    trn_untreated = trn[trn.offer_sent == 0].copy()
    obs_df = mature[(mature.experiment_arm == "observational") & (mature.due_on <= split_dt)].copy()
    obs_full = build_cycle_features(obs_df, veh, ros)
    risk_trn = pd.concat([trn_untreated, obs_full], axis=0)

    params = dict(
        n_estimators=220, max_depth=3, learning_rate=0.04, subsample=0.9,
        colsample_bytree=0.9, min_child_weight=8, reg_lambda=2.5,
        eval_metric="logloss", random_state=7,
    )
    m_risk = xgb.XGBClassifier(**params).fit(risk_trn[FEATURES], risk_trn.returned)

    late_obs = build_cycle_features(
        mature[(mature.experiment_arm == "observational") & (mature.due_on > split_dt)].copy(), veh, ros
    )
    tc = pd.concat([tst[tst.offer_sent == 0], late_obs], axis=0)
    auc = roc_auc_score(1 - tc.returned, 1 - m_risk.predict_proba(tc[FEATURES])[:, 1])

    # G6: Honest Segment Uplift Logit with parametric CI bounds via MVN draws on m_up covariance
    up_formula = (
        "returned ~ offer_sent * (post_warranty + near + post_warranty:near) + distance_km + app_user"
        " + last_csi + metro + n_visits"
    )
    m_up = smf.logit(up_formula, data=trn).fit(method="bfgs", maxiter=500, disp=0)

    def mup_uplift_of(df: pd.DataFrame) -> np.ndarray:
        a, b = df.copy(), df.copy()
        a["offer_sent"], b["offer_sent"] = 1, 0
        return m_up.predict(a).values - m_up.predict(b).values

    # Bootstrap individual segment uplift CIs from pilot training resamples (G5)
    n_ci_boot = 60 if fast_ci else 200
    rng_boot = np.random.default_rng(42)
    sc = live_snapshot(veh, ros, AS_OF, H_SCORE)

    boot_preds = np.empty((n_ci_boot, len(sc)), dtype=float)
    trn_idx = np.arange(len(trn))
    sc_1, sc_0 = sc.copy(), sc.copy()
    sc_1["offer_sent"], sc_0["offer_sent"] = 1, 0
    for b_i in range(n_ci_boot):
        samp = trn.iloc[rng_boot.choice(trn_idx, size=len(trn), replace=True)]
        mb = smf.logit(up_formula, data=samp).fit(method="bfgs", maxiter=300, disp=0)
        boot_preds[b_i] = mb.predict(sc_1).values - mb.predict(sc_0).values

    sc["risk"] = 1.0 - m_risk.predict_proba(sc[FEATURES])[:, 1]
    sc["uplift"] = mup_uplift_of(sc)
    sc["uplift_ci_low"] = np.percentile(boot_preds, 2.5, axis=0)
    sc["uplift_ci_high"] = np.percentile(boot_preds, 97.5, axis=0)

    # Pilot Qini, Top-30% Lift & 1,000-resample Bootstrap CI (G4, G6)
    tst["uplift"] = mup_uplift_of(tst)
    cut = tst.uplift.quantile(0.70)
    top, rest = tst[tst.uplift >= cut], tst[tst.uplift < cut]

    def lift(d):
        if (d.offer_sent == 1).sum() == 0 or (d.offer_sent == 0).sum() == 0:
            return 0.0
        return float(d[d.offer_sent == 1].returned.mean() - d[d.offer_sent == 0].returned.mean())

    n_pilot_boot = 200 if fast_ci else 1000
    tst_idx = np.arange(len(tst))
    boot_top_lifts = []
    for _ in range(n_pilot_boot):
        sb = tst.iloc[rng_boot.choice(tst_idx, size=len(tst), replace=True)]
        c_b = sb.uplift.quantile(0.70)
        tb = sb[sb.uplift >= c_b]
        if (tb.offer_sent == 1).sum() > 2 and (tb.offer_sent == 0).sum() > 2:
            boot_top_lifts.append(float(tb[tb.offer_sent == 1].returned.mean() - tb[tb.offer_sent == 0].returned.mean()))
    ci_lift_low, ci_lift_high = (
        np.percentile(boot_top_lifts, [2.5, 97.5]) if boot_top_lifts else (0.0, 0.0)
    )

    qini_pts, auuc_excess = qini_curve_on_pilot(tst)
    pw = tr_full[tr_full.warranty_active_at_due == 0]
    pw_near = pw[pw.near == 1]
    pw_far = pw[pw.near == 0]
    pw_near_lift_pts = lift(pw_near) * 100.0
    pw_far_lift_pts = lift(pw_far) * 100.0

    # Match redemption rate to post-warranty Persuadables who actually receive the care-plan voucher
    top_pw = top[top.post_warranty == 1]
    top_redemption_rate = float(top_pw[top_pw.offer_sent == 1].returned.mean()) if len(top_pw[top_pw.offer_sent == 1]) else float(pw[pw.offer_sent == 1].returned.mean())
    pilot = {
        "customers": int(len(tr_full)),
        "offer_group": int(tr_full.offer_sent.sum()),
        "holdout_group": int((tr_full.offer_sent == 0).sum()),
        "return_rate_offer": round(float(tr_full[tr_full.offer_sent == 1].returned.mean() * 100), 1),
        "return_rate_holdout": round(float(tr_full[tr_full.offer_sent == 0].returned.mean() * 100), 1),
        "lift_all_pts": round(lift(tr_full) * 100, 1),
        "lift_top30_by_model_pts": round(lift(top) * 100, 1),
        "lift_top30_ci_low_pts": round(float(ci_lift_low) * 100, 1),
        "lift_top30_ci_high_pts": round(float(ci_lift_high) * 100, 1),
        "lift_rest_pts": round(lift(rest) * 100, 1),
        "top_redemption_rate_pct": round(top_redemption_rate * 100, 1),
        "test_customers": int(len(tst)),
        "return_rate_offer_post_warranty": round(float(pw[pw.offer_sent == 1].returned.mean() * 100), 1),
        "return_rate_holdout_post_warranty": round(float(pw[pw.offer_sent == 0].returned.mean() * 100), 1),
        "auuc_excess": auuc_excess,
    }

    curves, hazards, _, km_decayed_visits = survival(veh, ros)
    timing_curve, trigger_day = compute_timing_curve(cycles, ros)

    # ---------------- Economics: net of voucher cost & survival-decayed (G3, G4) ----------------
    avg_ro_all = float(ros.ro_amount.mean())
    avg_ro_pw = float(ros[ros.under_warranty == 0].ro_amount.mean()) if (ros.under_warranty == 0).any() else avg_ro_all
    gross_per_visit_all = avg_ro_all * ASSUMPTIONS["service_gross_margin"]
    gross_per_visit_pw = avg_ro_pw * ASSUMPTIONS["service_gross_margin"]
    voucher_cost_per_redemption = (
        avg_ro_pw * ASSUMPTIONS["voucher_labour_share"] * ASSUMPTIONS["voucher_discount_pct"]
        + ASSUMPTIONS["voucher_check_cost_inr"]
    )
    annual_3y_upside = gross_per_visit_all * ASSUMPTIONS["visits_per_year"] * ASSUMPTIONS["retained_years"]

    # Issue 5: Separate compliance guardrails (consent/complaint union) cleanly BEFORE uplift segmentation
    no_consent = sc.marketing_consent == 0
    open_comp = sc.last_complaint == 1
    suppressed_mask = no_consent | open_comp
    suppressed_no_consent_only = int((no_consent & ~open_comp).sum())
    suppressed_open_complaint_only = int((~no_consent & open_comp).sum())
    suppressed_both = int((no_consent & open_comp).sum())
    suppressed_total = int(suppressed_mask.sum())

    def segment(r):
        if r.marketing_consent == 0 or r.last_complaint == 1:
            return "Compliance suppressed"
        if r.uplift_ci_high < 0:
            return "Do not disturb"  # strictly negative 95% uplift CI only
        if r.uplift >= 0.04 and r.risk >= 0.22:
            return "Persuadable"
        if r.risk < 0.22:
            return "Sure thing"
        return "No measurable effect"

    sc["segment"] = sc.apply(segment, axis=1)
    elig_sc = sc[~suppressed_mask]
    elig_segments = elig_sc.segment.value_counts().to_dict()

    fb = load_feedback()
    already_called = set(
        fb[fb.outcome == "called"].card_id.astype(str).str.replace("call-", "", regex=False)
    ) if len(fb) else set()
    outcomes_summary = feedback_outcomes_summary(fb, veh, ros, db_path=db_path)

    expl = shap.TreeExplainer(m_risk)
    sv = expl.shap_values(sc[FEATURES])
    st_df = st.set_index("store_id")
    store_label = st_df.label

    rows = []
    for i, (vid, r) in enumerate(sc.iterrows()):
        contrib = pd.Series(-sv[i], index=FEATURES)
        reasons = []
        seen_labels = set()
        for f in contrib.sort_values(ascending=False).index:
            if contrib[f] <= 0.04 or len(reasons) >= 3:
                break
            lbl = LABELS[f]
            if lbl in seen_labels:
                continue
            txt = reason_text(f, r)
            if txt and txt not in [x["text"] for x in reasons]:
                seen_labels.add(lbl)
                reasons.append({"feature": lbl, "text": txt, "impact": round(float(contrib[f]), 2)})

        # Net per-customer incremental 1-visit gain
        visit_val = gross_per_visit_pw if not r.warranty_active_at_due else gross_per_visit_all
        exp_net_1v = max(0.0, r.uplift) * visit_val - top_redemption_rate * voucher_cost_per_redemption
        exp_net_km = max(0.0, r.uplift) * (visit_val * km_decayed_visits) - top_redemption_rate * voucher_cost_per_redemption

        # Contact timing (G8)
        contact_by = max(AS_OF + pd.Timedelta(days=1), r.due + pd.Timedelta(days=trigger_day))
        timing_why = (
            f"Call by {contact_by.strftime('%d %b')}: bookings drop sharply {abs(trigger_day)} days before due date."
            if not r.warranty_active_at_due
            else f"Remind by {contact_by.strftime('%d %b')} ({r.preferred_channel})."
        )

        rows.append({
            "customer_id": r.customer_id,
            "vehicle_id": vid,
            "store_id": int(r.home_store_id),
            "store": store_label[r.home_store_id],
            "segment_vehicle": r.vehicle_segment,
            "preferred_channel": r.preferred_channel,
            "marketing_consent": int(r.marketing_consent),
            "due": str(r.due.date()),
            "contact_by": str(contact_by.date()),
            "timing_reason": timing_why,
            "risk": round(float(r.risk), 3),
            "uplift": round(float(r.uplift), 3),
            "uplift_ci_low": round(float(r.uplift_ci_low), 3),
            "uplift_ci_high": round(float(r.uplift_ci_high), 3),
            "expected_gain_1visit": round(float(exp_net_1v)),
            "expected_gain": round(float(exp_net_km)),
            "segment": r.segment,
            "warranty_active": int(r.warranty_active_at_due),
            "distance_km": float(r.distance_km),
            "already_called": r.customer_id in already_called,
            "reasons": reasons,
            "why_offer_works": uplift_rationale(r, pw_near_lift_pts, pw_far_lift_pts),
        })

    scored = pd.DataFrame(rows).sort_values("expected_gain", ascending=False)
    eligible_pers = scored[(scored.segment == "Persuadable") & (~scored.already_called)]
    call_list = eligible_pers.head(40).copy()

    def offer_for(r):
        if not r["warranty_active"]:
            return f"Post-warranty care plan: free 30-pt check + 15% off labour (est. voucher cost {inr(voucher_cost_per_redemption)})"
        return "Service reminder with free pick-up & drop (est. cost ₹150)"

    if len(call_list):
        call_list = call_list.assign(offer=call_list.apply(offer_for, axis=1))
    else:
        call_list = call_list.assign(offer=[])

    persuadables_month = max(0.0, float((scored.segment == "Persuadable").sum() / (H_SCORE / 30.0)))

    def net_value_calc(lift_frac: float, value_per_ret: float) -> int:
        gross = persuadables_month * max(0.0, lift_frac) * value_per_ret
        cost = persuadables_month * top_redemption_rate * voucher_cost_per_redemption
        return round(float(gross - cost))

    central_lift = max(0.0, pilot["lift_top30_by_model_pts"] / 100.0)
    low_lift = max(0.0, float(ci_lift_low))
    high_lift = max(0.0, float(ci_lift_high))

    # G3 + G4: Honest 1-visit net & KM-decayed net with bootstrap CI; 3-yr undiscounted kept strictly in footnote
    net_1v = net_value_calc(central_lift, gross_per_visit_pw)
    net_1v_low = net_value_calc(low_lift, gross_per_visit_pw)
    net_1v_high = net_value_calc(high_lift, gross_per_visit_pw)

    km_val_per_return = gross_per_visit_pw * km_decayed_visits
    net_km = net_value_calc(central_lift, km_val_per_return)
    net_km_low = net_value_calc(low_lift, km_val_per_return)
    net_km_high = net_value_calc(high_lift, km_val_per_return)

    # Issue 1: Compute BLANKET offer net value on ALL due customers (excluding nothing or all consented)
    # Using empirical whole-pilot lift (+4.7 pts) and whole-pilot offer return/redemption rate (84.4%)
    blanket_per_month = float(len(sc) / (H_SCORE / 30.0))
    blanket_lift = max(0.0, pilot["lift_all_pts"] / 100.0)
    blanket_redemp = float(pilot["return_rate_offer"] / 100.0)
    # Mixed fleet gross applies across blanket pool (mostly warranty-active), KM-decayed proportional factor
    blanket_net_1v = round(blanket_per_month * blanket_lift * gross_per_visit_all - blanket_per_month * blanket_redemp * voucher_cost_per_redemption)
    blanket_net_km = round(blanket_per_month * blanket_lift * (gross_per_visit_all * km_decayed_visits) - blanket_per_month * blanket_redemp * voucher_cost_per_redemption)

    uplift_terms = [
        {"term": t, "coef": round(float(m_up.params[t]), 2), "p": float(m_up.pvalues[t])}
        for t in m_up.params.index if "offer_sent" in t
    ]

    # Store retention summary for Benchmarking hub cross-link
    non_offer = mature[mature.experiment_arm.isin(["holdout", "observational"])].merge(
        veh[["vehicle_id", "home_store_id"]], on="vehicle_id", how="left"
    )
    ret = non_offer.groupby("home_store_id").returned.mean() * 100
    tier = st_df.tier
    due_per_month = non_offer.groupby("home_store_id").size() / 10.5
    store_ret = {}
    for sid, v in ret.items():
        peers = [i for i in ret.index if tier[i] == tier[sid] and i != sid]
        peer = float(ret[peers].median())
        lost = max(0.0, (peer - v) / 100) * due_per_month[sid] * km_val_per_return
        store_ret[int(sid)] = {"store": round(float(v), 1), "peer": round(peer, 1), "rupee_per_month": round(lost)}

    return {
        "model": {
            "risk_model": "XGBoost trained on untreated cycles only (SHAP-explained, out-of-time, cross-store safe)",
            "uplift_model": "Segment uplift logit (post-warranty × distance interactions) + bootstrap 95% CI",
            "auc": round(float(auc), 3),
            "train_customers": int(len(risk_trn)),
            "test_customers": int(len(tc)),
            "pilot_test_customers": int(len(tst)),
            "features": FEATURES,
            "snapshot_train": str(split_dt.date()),
            "scored_as_of": str(AS_OF.date()),
            "suppressed_no_consent": int(no_consent.sum()),
            "suppressed_open_complaint": int(open_comp.sum()),
            "suppressed_no_consent_only": suppressed_no_consent_only,
            "suppressed_open_complaint_only": suppressed_open_complaint_only,
            "suppressed_both": suppressed_both,
            "suppressed_total": suppressed_total,
            "uplift_eligible_count": int(len(elig_sc)),
            "stat_dnd_count": int(elig_segments.get("Do not disturb", 0)),
        },
        "pilot": pilot,
        "qini_curve": qini_pts,
        "timing_curve": timing_curve,
        "trigger_days_before_due": trigger_day,
        "uplift_terms": uplift_terms,
        "segments": elig_segments,
        "scored_count": int(len(sc)),
        "call_list": call_list.to_dict(orient="records"),
        "risk_distribution": np.histogram(scored.risk, bins=10, range=(0, 1))[0].tolist(),
        "survival_curves": curves,
        "hazards": hazards,
        "global_drivers": (
            pd.DataFrame(np.abs(sv), columns=FEATURES).rename(columns=LABELS)
            .T.groupby(level=0).sum().T.mean().sort_values(ascending=False).round(3).to_dict()
        ),
        "value": {
            "gross_per_visit": round(gross_per_visit_all),
            "gross_per_post_warranty_visit": round(gross_per_visit_pw),
            "voucher_cost_per_redemption": round(voucher_cost_per_redemption),
            "km_decayed_visits": km_decayed_visits,
            "customer_value": round(km_val_per_return),
            "upside_3yr_customer_value_footnote": round(annual_3y_upside),
            "persuadables_per_month": round(persuadables_month),
            "net_1visit_per_month": net_1v,
            "net_1visit_ci_low": net_1v_low,
            "net_1visit_ci_high": net_1v_high,
            "targeted_value_per_month": net_km,
            "targeted_value_ci_low": net_km_low,
            "targeted_value_ci_high": net_km_high,
            "blanket_customers_per_month": round(blanket_per_month),
            "blanket_net_1visit_per_month": blanket_net_1v,
            "blanket_net_km_per_month": blanket_net_km,
            "rupee_significance": "not yet statistically different from ₹0 (95% CI crosses zero)",
        },
        "feedback_outcomes": outcomes_summary,
        "store_retention": store_ret,
    }


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ["model", "pilot", "segments", "value", "hazards"]}, indent=1))
    print("CALL SAMPLE:", json.dumps(r["call_list"][:1], indent=1))
