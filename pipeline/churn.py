"""
2.1 Churn & win-back.

- Snapshot features for every customer whose next service falls due soon.
- Two XGBoost models (T-learner) trained on the randomised win-back pilot:
  P(return | no offer) gives churn risk; P(return | offer) - P(return | no offer)
  gives the uplift of sending the offer to *this* customer.
- SHAP explains each customer's risk in plain words.
- Kaplan-Meier + Cox PH show when and why customers drift away.
- Pilot holdout proves the offer's value.
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common import AS_OF, ASSUMPTIONS, inr, load, stores

T0 = pd.Timestamp("2026-04-30")   # training snapshot
H_TRAIN = 135                     # due within 120 days of T0
H_SCORE = 60                      # "this week / next 60 days" list at AS_OF
GRACE = 60

FEATURES = ["warranty_active_at_due", "months_since_purchase", "distance_km", "app_user", "n_visits",
            "avg_ro_amount", "last_csi", "last_wait_hours", "last_promise_missed", "metro",
            "seg_Hatchback", "seg_Sedan", "seg_Compact SUV", "seg_Premium SUV"]

LABELS = {
    "warranty_active_at_due": "Warranty", "months_since_purchase": "Car age", "distance_km": "Distance",
    "app_user": "App user", "n_visits": "Visit history", "avg_ro_amount": "Bill size",
    "last_csi": "Last visit score", "last_wait_hours": "Last wait", "last_promise_missed": "Last car late",
    "metro": "Metro/town", "seg_Hatchback": "Car type", "seg_Sedan": "Car type",
    "seg_Compact SUV": "Car type", "seg_Premium SUV": "Car type",
}


def snapshot(cust, ros, as_of, horizon):
    past = ros[ros.date <= as_of].sort_values("date")
    agg = past.groupby("customer_id").agg(
        n_visits=("ro_id", "size"), last_visit=("date", "max"), avg_ro_amount=("ro_amount", "mean"),
        last_csi=("service_csi_score", "last"), last_wait_hours=("wait_hours", "last"),
        last_promise_missed=("promise_missed", "last"), last_store=("store_id", "last"))
    df = cust.set_index("customer_id").join(agg)
    df = df[df.purchase_date <= as_of].copy()
    df["n_visits"] = df.n_visits.fillna(0)
    df["last_event"] = df.last_visit.fillna(df.purchase_date)
    df["due"] = df.last_event + pd.to_timedelta(df.service_interval_days, unit="D")
    df = df[(df.due > as_of) & (df.due <= as_of + pd.Timedelta(days=horizon))].copy()
    df["warranty_active_at_due"] = (df.due <= df.warranty_end).astype(int)
    df["months_since_purchase"] = ((as_of - df.purchase_date).dt.days / 30.4).round(1)
    df["avg_ro_amount"] = df.avg_ro_amount.fillna(0)
    df["last_csi"] = df.last_csi.fillna(8.5)
    df["last_wait_hours"] = df.last_wait_hours.fillna(4.0)
    df["last_promise_missed"] = df.last_promise_missed.fillna(0)
    df["metro"] = df.home_store_id.isin([1, 2, 3, 4, 5, 6]).astype(int)
    for s in ["Hatchback", "Sedan", "Compact SUV", "Premium SUV"]:
        df[f"seg_{s}"] = (df.vehicle_segment == s).astype(int)
    df["months_since_warranty_end"] = ((df.due - df.warranty_end).dt.days / 30.4).round(0)
    return df


def label_returns(df, ros):
    v = ros[["customer_id", "date"]].merge(df[["due"]].reset_index(), on="customer_id")
    hit = v[(v.date >= v.due - pd.Timedelta(days=30)) & (v.date <= v.due + pd.Timedelta(days=GRACE))]
    return df.index.isin(hit.customer_id.unique()).astype(int)


def reason_text(feat, row):
    if feat == "warranty_active_at_due":
        if row.warranty_active_at_due:
            return None
        m = int(max(0, row.months_since_warranty_end))
        return f"Warranty ended {m} month{'s' if m != 1 else ''} before this service" if m > 0 else "Warranty ends right at this service"
    if feat == "distance_km":
        return f"Lives {row.distance_km:.0f} km from the workshop"
    if feat == "app_user":
        return "Not on the dealer app" if not row.app_user else None
    if feat == "last_csi":
        return f"Scored the last visit {row.last_csi * 10:.0f}/100"
    if feat == "last_promise_missed":
        return "Car was delivered late last time" if row.last_promise_missed else None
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


def survival(cust, ros):
    last = ros.groupby("customer_id").date.max()
    df = cust.set_index("customer_id").join(last.rename("last_visit"))
    df["last_event"] = df.last_visit.fillna(df.purchase_date)
    df["next_due"] = df.last_event + pd.to_timedelta(df.service_interval_days, unit="D")
    df["churned"] = (df.next_due + pd.Timedelta(days=GRACE) < AS_OF).astype(int)
    df["end"] = np.where(df.churned == 1, df.next_due, AS_OF)
    df["months"] = ((pd.to_datetime(df.end) - df.purchase_date).dt.days / 30.4).clip(lower=0.1)
    df["metro"] = df.home_store_id.isin([1, 2, 3, 4, 5, 6]).astype(int)
    df["extended_warranty"] = (df.warranty_years == 5).astype(int)
    avg_csi = ros.groupby("customer_id").service_csi_score.mean()
    df["avg_csi"] = avg_csi.reindex(df.index).fillna(8.5)

    curves = {}
    for name, mask in {"Standard warranty (2-3 yr)": df.extended_warranty == 0,
                       "Extended warranty (5 yr)": df.extended_warranty == 1}.items():
        km = KaplanMeierFitter().fit(df[mask].months, df[mask].churned)
        grid = np.arange(0, 85, 3)
        curves[name] = [{"month": int(m), "still_with_us": round(float(km.predict(m)) * 100, 1)} for m in grid]

    cox_df = df[["months", "churned", "distance_km", "app_user", "metro", "extended_warranty", "avg_csi"]].copy()
    cox_df["distance_10km"] = cox_df.pop("distance_km") / 10
    cph = CoxPHFitter(penalizer=0.01).fit(cox_df, "months", "churned")
    hr = cph.summary[["exp(coef)", "p"]]
    names = {"distance_10km": "Every extra 10 km from the workshop", "app_user": "Uses the dealer app",
             "metro": "Metro customer", "extended_warranty": "Has extended warranty",
             "avg_csi": "Each +1 point of average service score"}
    hazards = [{"factor": names[k], "hazard_ratio": round(float(r["exp(coef)"]), 2), "p": float(r["p"])}
               for k, r in hr.iterrows()]
    return curves, hazards, df


def run():
    cust = load("customers", dates=("purchase_date", "warranty_end"))
    ros = load("repair_orders")
    st = stores()

    # ---------------- training snapshot on the randomised pilot ----------------
    tr = snapshot(cust, ros, T0, H_TRAIN)
    tr = tr[tr.in_pilot == 1].copy()
    tr["returned"] = label_returns(tr, ros)
    tr["post_warranty"] = 1 - tr.warranty_active_at_due
    tr["near"] = (tr.distance_km < 25).astype(int)
    idx_tr, idx_te = train_test_split(tr.index, test_size=0.3, random_state=7, stratify=tr.offer_sent)
    trn, tst = tr.loc[idx_tr].copy(), tr.loc[idx_te].copy()

    # Risk model: XGBoost on everyone, offer as a feature; risk = P(no return | no offer)
    params = dict(n_estimators=300, max_depth=3, learning_rate=0.04, subsample=0.9, colsample_bytree=0.9,
                  min_child_weight=5, reg_lambda=2.0, eval_metric="logloss", random_state=7)
    XF = FEATURES + ["offer_sent"]
    m_risk = xgb.XGBClassifier(**params).fit(trn[XF], trn.returned)

    def p_return(df, offer):
        X = df[FEATURES].copy()
        X["offer_sent"] = offer
        return m_risk.predict_proba(X[XF])[:, 1]
    tc = tst[tst.offer_sent == 0]
    auc = roc_auc_score(1 - tc.returned, 1 - p_return(tc, 0))

    # Uplift model: logistic regression with offer x segment interactions (explainable, stable on small data)
    import statsmodels.formula.api as smf
    up_formula = ("returned ~ offer_sent * (post_warranty + post_warranty:near) + distance_km + app_user"
                  " + last_csi + metro + n_visits")
    m_up = smf.logit(up_formula, data=trn).fit(disp=0)

    def uplift_of(df):
        a, b = df.copy(), df.copy()
        a["offer_sent"], b["offer_sent"] = 1, 0
        return m_up.predict(a).values - m_up.predict(b).values
    uplift_terms = [{"term": t, "coef": round(float(m_up.params[t]), 2), "p": float(m_up.pvalues[t])}
                    for t in m_up.params.index if "offer_sent" in t]

    tst["uplift"] = uplift_of(tst)
    cut = tst.uplift.quantile(0.7)
    top, rest = tst[tst.uplift >= cut], tst[tst.uplift < cut]

    def lift(d):
        return float(d[d.offer_sent == 1].returned.mean() - d[d.offer_sent == 0].returned.mean())

    # pilot holdout, all pilot customers
    pilot = {
        "customers": int(len(tr)),
        "offer_group": int(tr.offer_sent.sum()), "holdout_group": int((tr.offer_sent == 0).sum()),
        "return_rate_offer": round(float(tr[tr.offer_sent == 1].returned.mean() * 100), 1),
        "return_rate_holdout": round(float(tr[tr.offer_sent == 0].returned.mean() * 100), 1),
        "lift_all_pts": round(lift(tr) * 100, 1),
        "lift_top30_by_model_pts": round(lift(top) * 100, 1),
        "lift_rest_pts": round(lift(rest) * 100, 1),
        "test_customers": int(len(tst)),
    }
    pw = tr[tr.warranty_active_at_due == 0]
    pilot["return_rate_offer_post_warranty"] = round(float(pw[pw.offer_sent == 1].returned.mean() * 100), 1)
    pilot["return_rate_holdout_post_warranty"] = round(float(pw[pw.offer_sent == 0].returned.mean() * 100), 1)

    # ---------------- score the live list at AS_OF ----------------
    sc = snapshot(cust, ros, AS_OF, H_SCORE)
    sc["post_warranty"] = 1 - sc.warranty_active_at_due
    sc["near"] = (sc.distance_km < 25).astype(int)
    sc["risk"] = 1 - p_return(sc, 0)
    sc["uplift"] = uplift_of(sc)
    gross_per_visit = ros.ro_amount.mean() * ASSUMPTIONS["service_gross_margin"]
    annual_value = gross_per_visit * ASSUMPTIONS["visits_per_year"] * ASSUMPTIONS["retained_years"]
    sc["expected_gain"] = sc.uplift.clip(lower=0) * annual_value

    def segment(r):
        if r.uplift >= 0.10 and r.risk >= 0.25:
            return "Persuadable"
        if r.risk < 0.2:
            return "Sure thing"
        if r.uplift < 0:
            return "Do not disturb"
        return "Hard to win"
    sc["segment"] = sc.apply(segment, axis=1)

    expl = shap.TreeExplainer(m_risk)
    Xs = sc[FEATURES].copy()
    Xs["offer_sent"] = 0
    sv = expl.shap_values(Xs[XF])[:, : len(FEATURES)]  # log-odds of RETURN; negative = pushes toward churn
    store_label = st.set_index("store_id").label
    rows = []
    for i, (cid, r) in enumerate(sc.iterrows()):
        contrib = pd.Series(-sv[i], index=FEATURES)  # positive = raises churn risk
        # merge segment dummies into one driver
        reasons = []
        for f in contrib.sort_values(ascending=False).index:
            if contrib[f] <= 0.05 or len(reasons) >= 3:
                break
            txt = reason_text(f, r)
            if txt and txt not in [x["text"] for x in reasons]:
                reasons.append({"feature": LABELS[f], "text": txt, "impact": round(float(contrib[f]), 2)})
        rows.append({
            "customer_id": cid, "store_id": int(r.home_store_id), "store": store_label[r.home_store_id],
            "segment_vehicle": r.vehicle_segment, "due": str(r.due.date()),
            "risk": round(float(r.risk), 3), "uplift": round(float(r.uplift), 3),
            "expected_gain": round(float(r.expected_gain)), "segment": r.segment,
            "warranty_active": int(r.warranty_active_at_due), "distance_km": float(r.distance_km),
            "reasons": reasons,
        })
    scored = pd.DataFrame(rows).sort_values("expected_gain", ascending=False)
    call_list = scored[scored.segment == "Persuadable"].head(40)

    def offer_for(r):
        if not r["warranty_active"]:
            return "Post-warranty care plan: free 30-point check + 15% off labour"
        return "Service reminder with pick-up & drop"
    call_list = call_list.assign(offer=call_list.apply(offer_for, axis=1))

    # monthly value: target persuadables vs blanket offer, using the pilot's measured lift
    persuadables_month = int((scored.segment == "Persuadable").sum() / (H_SCORE / 30))
    targeted_value = persuadables_month * (pilot["lift_top30_by_model_pts"] / 100) * annual_value

    curves, hazards, surv_df = survival(cust, ros)

    # service retention per store for the benchmarking hub (last 6 months of dues)
    recent = snapshot(cust, ros, pd.Timestamp("2025-12-01"), 290)
    recent["returned"] = label_returns(recent, ros)
    recent = recent[recent.offer_sent == 0]
    ret = recent.groupby("home_store_id").returned.mean() * 100
    tier = st.set_index("store_id").tier
    store_ret = {}
    due_per_month = recent.groupby("home_store_id").size() / (290 / 30.4)
    for sid, v in ret.items():
        peers = [i for i in ret.index if tier[i] == tier[sid] and i != sid]
        peer = float(ret[peers].median())
        lost = max(0.0, (peer - v) / 100) * due_per_month[sid] * annual_value
        store_ret[int(sid)] = {"store": round(float(v), 1), "peer": round(peer, 1), "rupee_per_month": round(lost)}

    return {
        "model": {"risk_model": "XGBoost (SHAP-explained)", "uplift_model": "Logistic regression with offer interactions, trained on randomised pilot", "auc": round(float(auc), 3), "train_customers": int(len(trn)), "test_customers": int(len(tst)),
                  "features": FEATURES, "snapshot_train": str(T0.date()), "scored_as_of": str(AS_OF.date())},
        "pilot": pilot,
        "uplift_terms": uplift_terms,
        "segments": scored.segment.value_counts().to_dict(),
        "scored_count": int(len(scored)),
        "call_list": call_list.to_dict(orient="records"),
        "risk_distribution": np.histogram(scored.risk, bins=10, range=(0, 1))[0].tolist(),
        "survival_curves": curves,
        "hazards": hazards,
        "global_drivers": (pd.DataFrame(np.abs(sv), columns=FEATURES).rename(columns=LABELS)
                           .T.groupby(level=0).sum().T.mean().sort_values(ascending=False).round(3).to_dict()),
        "value": {"gross_per_visit": round(gross_per_visit), "customer_value": round(annual_value),
                  "persuadables_per_month": persuadables_month, "targeted_value_per_month": round(targeted_value)},
        "store_retention": store_ret,
    }


if __name__ == "__main__":
    import json
    r = run()
    print(json.dumps({k: r[k] for k in ["model", "pilot", "segments", "value", "hazards", "global_drivers"]}, indent=1))
    print(json.dumps(r["call_list"][:3], indent=1))
    print(r["store_retention"])
    print({k: v[12] for k, v in r["survival_curves"].items()})
