"""
2.1 Churn & win-back (Dataset C).

- Uses unified customer + vehicle + cross-store repair_order + service_survey + service_outcome.
- Strictly enforces point-in-time RO history (< decision_on) and maturity (returned_in_group IS NOT NULL).
- Out-of-time split on the randomised win-back pilot for both risk (XGBoost + SHAP)
  and uplift (logistic regression with offer interactions).
- Respects marketing_consent == 1 (A05) and open complaint resolution (S03) before outreach,
  and excludes customers already logged in artifacts/feedback.jsonl.
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import shap
import statsmodels.formula.api as smf
import xgboost as xgb
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.metrics import roc_auc_score

from common import AS_OF, ASSUMPTIONS, inr, load_feedback, query, stores

H_SCORE = 60  # score vehicles falling due in next 60 days

FEATURES = [
    "warranty_active_at_due", "months_since_purchase", "months_post_warranty",
    "distance_km", "app_user", "prefers_weekend", "n_visits",
    "avg_ro_amount", "last_csi", "last_wait_hours", "last_promise_missed",
    "last_complaint", "metro",
    "seg_Hatchback", "seg_Sedan", "seg_Compact SUV", "seg_Premium SUV",
]

LABELS = {
    "warranty_active_at_due": "Warranty",
    "months_since_purchase": "Car age",
    "months_post_warranty": "Post-warranty months",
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


def load_service_tables():
    veh = query("""
        SELECT v.id AS vehicle_id, v.customer_id, v.selling_store_id, v.segment AS vehicle_segment,
               v.fuel, v.purchase_date, v.warranty_years, v.warranty_expiry, v.service_interval_days,
               c.home_store_id, c.marketing_consent, c.preferred_channel, c.distance_km, c.app_user
        FROM vehicle v
        JOIN customer c ON c.id = v.customer_id
    """, dates=("purchase_date", "warranty_expiry"))
    ros = query("""
        SELECT r.id AS ro_id, r.vehicle_id, r.customer_id, r.store_id, r.completed_on,
               r.job_type, r.ro_amount, r.under_warranty, r.promise_missed, r.wait_hours,
               r.complaint_noted, s.score AS service_csi_score
        FROM repair_order r
        LEFT JOIN service_survey s ON s.ro_id = r.id
    """, dates=("completed_on",))
    cycles = query("""
        SELECT id AS cycle_id, vehicle_id, decision_on, due_on, followup_end,
               experiment_arm, prefers_weekend, warranty_active_at_due, returned_in_group
        FROM service_outcome
    """, dates=("decision_on", "due_on", "followup_end"))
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
    for name, mask in {
        "Standard warranty (2-3 yr)": df.extended_warranty == 0,
        "Extended warranty (5 yr)": df.extended_warranty == 1,
    }.items():
        km = KaplanMeierFitter().fit(df[mask].months, df[mask].churned)
        grid = np.arange(0, 85, 3)
        curves[name] = [{"month": int(m), "still_with_us": round(float(km.predict(m)) * 100, 1)} for m in grid]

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
    return curves, hazards, df


def run():
    veh, ros, cycles = load_service_tables()
    st = stores()

    # ---------------- mature randomised pilot + observational history ----------------
    mature = cycles[cycles.returned_in_group.notna()].copy()
    mature["returned"] = mature.returned_in_group.astype(int)
    pilot_df = mature[mature.experiment_arm.isin(["offer", "holdout"])].copy()
    tr_full = build_cycle_features(pilot_df, veh, ros)

    # Out-of-time split inside the pilot window (first 65% by due_on train, last 35% test)
    split_dt = tr_full.due_on.quantile(0.65)
    trn = tr_full[tr_full.due_on <= split_dt].copy()
    tst = tr_full[tr_full.due_on > split_dt].copy()

    # Risk model: trained on mature non-offer history + pilot train for strong out-of-time generalisation
    obs_df = mature[(mature.experiment_arm == "observational") & (mature.due_on <= split_dt)].copy()
    obs_full = build_cycle_features(obs_df, veh, ros)
    risk_trn = pd.concat([trn, obs_full], axis=0)

    params = dict(
        n_estimators=220, max_depth=3, learning_rate=0.04, subsample=0.9,
        colsample_bytree=0.9, min_child_weight=8, reg_lambda=2.5,
        eval_metric="logloss", random_state=7,
    )
    XF = FEATURES + ["offer_sent"]
    m_risk = xgb.XGBClassifier(**params).fit(risk_trn[XF], risk_trn.returned)

    def p_return(df, offer):
        X = df[FEATURES].copy()
        X["offer_sent"] = offer
        return m_risk.predict_proba(X[XF])[:, 1]

    # Evaluate out-of-time AUC on held-out pilot holdout + late observational cycles
    late_obs = build_cycle_features(
        mature[(mature.experiment_arm == "observational") & (mature.due_on > split_dt)].copy(), veh, ros
    )
    tc = pd.concat([tst[tst.offer_sent == 0], late_obs], axis=0)
    auc = roc_auc_score(1 - tc.returned, 1 - p_return(tc, 0))

    # Uplift model: logistic regression with offer x post-warranty interactions on pilot train
    up_formula = (
        "returned ~ offer_sent * (post_warranty + near + post_warranty:near) + distance_km + app_user"
        " + last_csi + metro + n_visits"
    )
    m_up = smf.logit(up_formula, data=trn).fit(method="bfgs", maxiter=500, disp=0)

    def uplift_of(df):
        a, b = df.copy(), df.copy()
        a["offer_sent"], b["offer_sent"] = 1, 0
        return m_up.predict(a).values - m_up.predict(b).values

    uplift_terms = [
        {"term": t, "coef": round(float(m_up.params[t]), 2), "p": float(m_up.pvalues[t])}
        for t in m_up.params.index if "offer_sent" in t
    ]

    tst["uplift"] = uplift_of(tst)
    cut = tst.uplift.quantile(0.70)
    top, rest = tst[tst.uplift >= cut], tst[tst.uplift < cut]

    def lift(d):
        if (d.offer_sent == 1).sum() == 0 or (d.offer_sent == 0).sum() == 0:
            return 0.0
        return float(d[d.offer_sent == 1].returned.mean() - d[d.offer_sent == 0].returned.mean())

    pilot = {
        "customers": int(len(tr_full)),
        "offer_group": int(tr_full.offer_sent.sum()),
        "holdout_group": int((tr_full.offer_sent == 0).sum()),
        "return_rate_offer": round(float(tr_full[tr_full.offer_sent == 1].returned.mean() * 100), 1),
        "return_rate_holdout": round(float(tr_full[tr_full.offer_sent == 0].returned.mean() * 100), 1),
        "lift_all_pts": round(lift(tr_full) * 100, 1),
        "lift_top30_by_model_pts": round(lift(top) * 100, 1),
        "lift_rest_pts": round(lift(rest) * 100, 1),
        "test_customers": int(len(tst)),
    }
    pw = tr_full[tr_full.warranty_active_at_due == 0]
    pilot["return_rate_offer_post_warranty"] = round(float(pw[pw.offer_sent == 1].returned.mean() * 100), 1)
    pilot["return_rate_holdout_post_warranty"] = round(float(pw[pw.offer_sent == 0].returned.mean() * 100), 1)

    # ---------------- score live vehicles due in next 60 days ----------------
    sc = live_snapshot(veh, ros, AS_OF, H_SCORE)
    fb = load_feedback()
    already_called = set(
        fb[fb.outcome == "called"].card_id.str.replace("call-", "", regex=False)
    ) if len(fb) else set()

    sc["risk"] = 1 - p_return(sc, 0)
    sc["uplift"] = uplift_of(sc)
    gross_per_visit = ros.ro_amount.mean() * ASSUMPTIONS["service_gross_margin"]
    annual_value = gross_per_visit * ASSUMPTIONS["visits_per_year"] * ASSUMPTIONS["retained_years"]
    sc["expected_gain"] = sc.uplift.clip(lower=0) * annual_value

    def segment(r):
        if r.marketing_consent == 0 or r.last_complaint == 1:
            return "Do not disturb"
        if r.uplift >= 0.05 and r.risk >= 0.25:
            return "Persuadable"
        if r.risk < 0.22:
            return "Sure thing"
        if r.uplift < 0:
            return "Do not disturb"
        return "Hard to win"

    sc["segment"] = sc.apply(segment, axis=1)

    expl = shap.TreeExplainer(m_risk)
    Xs = sc[FEATURES].copy()
    Xs["offer_sent"] = 0
    sv = expl.shap_values(Xs[XF])[:, : len(FEATURES)]
    store_label = st.set_index("store_id").label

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
        rows.append({
            "customer_id": r.customer_id,
            "vehicle_id": vid,
            "store_id": int(r.home_store_id),
            "store": store_label[r.home_store_id],
            "segment_vehicle": r.vehicle_segment,
            "preferred_channel": r.preferred_channel,
            "marketing_consent": int(r.marketing_consent),
            "due": str(r.due.date()),
            "risk": round(float(r.risk), 3),
            "uplift": round(float(r.uplift), 3),
            "expected_gain": round(float(r.expected_gain)),
            "segment": r.segment,
            "warranty_active": int(r.warranty_active_at_due),
            "distance_km": float(r.distance_km),
            "already_called": r.customer_id in already_called,
            "reasons": reasons,
        })
    scored = pd.DataFrame(rows).sort_values("expected_gain", ascending=False)
    eligible_pers = scored[(scored.segment == "Persuadable") & (~scored.already_called)]
    call_list = eligible_pers.head(40).copy()

    def offer_for(r):
        if not r["warranty_active"]:
            return "Post-warranty care plan: free 30-point check + 15% off labour"
        return "Service reminder with pick-up & drop"

    if len(call_list):
        call_list = call_list.assign(offer=call_list.apply(offer_for, axis=1))
    else:
        call_list = call_list.assign(offer=[])

    persuadables_month = int((scored.segment == "Persuadable").sum() / (H_SCORE / 30))
    targeted_value = persuadables_month * max(0.0, pilot["lift_top30_by_model_pts"] / 100.0) * annual_value

    curves, hazards, _ = survival(veh, ros)

    # Cross-store group service retention per store for benchmarking hub
    non_offer = mature[mature.experiment_arm.isin(["holdout", "observational"])].merge(
        veh[["vehicle_id", "home_store_id"]], on="vehicle_id", how="left"
    )
    ret = non_offer.groupby("home_store_id").returned.mean() * 100
    tier = st.set_index("store_id").tier
    due_per_month = non_offer.groupby("home_store_id").size() / 10.5
    store_ret = {}
    for sid, v in ret.items():
        peers = [i for i in ret.index if tier[i] == tier[sid] and i != sid]
        peer = float(ret[peers].median())
        lost = max(0.0, (peer - v) / 100) * due_per_month[sid] * annual_value
        store_ret[int(sid)] = {"store": round(float(v), 1), "peer": round(peer, 1), "rupee_per_month": round(lost)}

    return {
        "model": {
            "risk_model": "XGBoost (SHAP-explained, out-of-time, cross-store safe)",
            "uplift_model": "Logistic regression with offer interactions, trained on randomised pilot",
            "auc": round(float(auc), 3),
            "train_customers": int(len(risk_trn)),
            "test_customers": int(len(tc)),
            "pilot_test_customers": int(len(tst)),
            "features": FEATURES,
            "snapshot_train": str(split_dt.date()),
            "scored_as_of": str(AS_OF.date()),
            "suppressed_no_consent": int((sc.marketing_consent == 0).sum()),
            "suppressed_open_complaint": int((sc.last_complaint == 1).sum()),
        },
        "pilot": pilot,
        "uplift_terms": uplift_terms,
        "segments": scored.segment.value_counts().to_dict(),
        "scored_count": int(len(scored)),
        "call_list": call_list.to_dict(orient="records"),
        "risk_distribution": np.histogram(scored.risk, bins=10, range=(0, 1))[0].tolist(),
        "survival_curves": curves,
        "hazards": hazards,
        "global_drivers": (
            pd.DataFrame(np.abs(sv), columns=FEATURES).rename(columns=LABELS)
            .T.groupby(level=0).sum().T.mean().sort_values(ascending=False).round(3).to_dict()
        ),
        "value": {
            "gross_per_visit": round(gross_per_visit),
            "customer_value": round(annual_value),
            "persuadables_per_month": persuadables_month,
            "targeted_value_per_month": round(targeted_value),
        },
        "store_retention": store_ret,
    }


if __name__ == "__main__":
    import json
    r = run()
    print(json.dumps({k: r[k] for k in ["model", "pilot", "segments", "value", "hazards"]}, indent=1))
    print(json.dumps(r["call_list"][:2], indent=1))
