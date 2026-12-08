"""
2.4 F&I compliance & fairness auditor (Dataset C).

Addresses review gaps G19–G21:
- G19: Two-axis verdict matrix separates Excess Attach (deal-clustered GLM) from Conduct Signals
       (missing disclosure rate & 30d cancellations). `FA-01-2` lands in "High performer: light check"
       rather than being falsely branded a pusher; `FA-03-1` & `FA-08-2` land in "Conduct review".
- G20: Applies Holm-Bonferroni correction across vulnerable-group parity tests (`p_adj`), removing
       uncorrected false significance, and frames strictly under IRDAI fair-practice guidelines.
- G21: Computes an explicit weighted Composite Conduct Score combining peer z-scores of excess attach (0.25),
       missing disclosures (0.45), and 30d cancellations (0.30).
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from common import holm, query, stores

CONTROLS = [
    "prod_insurance", "financed", "log_price", "used", "first_time_buyer", "rural",
    "seg_Sedan", "seg_Compact SUV", "seg_Premium SUV", "age_31-45", "age_46-60", "age_60+",
]

COMPOSITE_WEIGHTS = {
    "excess_attach": 0.25,
    "missing_disclosure": 0.45,
    "cancel_30d": 0.30,
}

VERDICT_LABELS = {
    "conduct_review": "Conduct review",
    "high_performer": "High performer: light check",
    "process_issue": "Process issue: disclosure training",
    "no_action": "No action",
}


def load_eligible_offers(db_path=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = query("""
        SELECT d.id AS deal_id, d.store_id, d.advisor_id AS fni_advisor_id,
               d.delivered_on AS date, d.new_used, d.vehicle_segment, d.price_lakh,
               d.financed, d.first_time_buyer, d.rural, d.customer_age_band,
               f.product, f.offered, f.accepted AS addon_attached,
               f.disclosure_recorded, f.fni_gross, f.cancelled_on
        FROM deal d
        JOIN fi_product f ON f.deal_id = d.id
        WHERE f.eligible = 1
    """, dates=("date", "cancelled_on"), db_path=db_path)
    df["missing_disclosure"] = ((df.addon_attached == 1) & df.disclosure_recorded.isna()).astype(int)
    df["cancelled_30d"] = df.cancelled_on.notna().astype(int)
    adv = query("SELECT id AS advisor_id, store_id, advisor_name FROM advisor", db_path=db_path)
    return df, adv


def design(d: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    X["prod_insurance"] = (d["product"] == "insurance_addon").astype(int)
    X["financed"] = d.financed
    X["log_price"] = np.log(d.price_lakh)
    X["used"] = (d.new_used == "Used").astype(int)
    X["first_time_buyer"] = d.first_time_buyer
    X["rural"] = d.rural
    for s in ["Sedan", "Compact SUV", "Premium SUV"]:
        X[f"seg_{s}"] = (d.vehicle_segment == s).astype(int)
    for a in ["31-45", "46-60", "60+"]:
        X[f"age_{a}"] = (d.customer_age_band == a).astype(int)
    return X.astype(float)


def fit_controlled(d: pd.DataFrame):
    X = design(d)
    adv = pd.get_dummies(d.fni_advisor_id).astype(float)
    M = pd.concat([X, adv], axis=1)
    res = sm.GLM(d.addon_attached, M, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d.deal_id.values}
    )
    a = res.params[adv.columns]
    cov = res.cov_params().loc[adv.columns, adv.columns]

    metro_adv = {aid: int(aid[3:5]) <= 6 for aid in adv.columns}
    k = len(adv.columns)
    C = np.zeros((k, k))
    for i, ai in enumerate(adv.columns):
        peers = [j for j, aj in enumerate(adv.columns) if metro_adv[aj] == metro_adv[ai]]
        C[i, peers] = -1.0 / len(peers)
        C[i, i] += 1.0

    eff = C @ a.values
    se = np.sqrt(np.diag(C @ cov.values @ C.T))
    z = eff / se
    p = 2 * stats.norm.sf(np.abs(z))
    cohort_mean = a.values - eff
    adv_index = {aid: i for i, aid in enumerate(adv.columns)}
    row_cohort = np.array([cohort_mean[adv_index[x]] for x in d.fni_advisor_id])
    lin_controls = X.values @ res.params[X.columns].values
    expected = 1 / (1 + np.exp(-(lin_controls + row_cohort)))
    return res, pd.DataFrame({"advisor_id": adv.columns, "effect": eff, "se": se, "z": z, "p": p}), expected


def run(db_path=None):
    d, adv_meta_df = load_eligible_offers(db_path=db_path)
    adv_meta = adv_meta_df.set_index("advisor_id")
    st = stores(db_path=db_path).set_index("store_id")

    res, eff, expected = fit_controlled(d)
    d["expected"] = expected

    group_rate = float(d.addon_attached.mean())
    group_cancel = float(d[d.addon_attached == 1].cancelled_30d.mean())
    group_missing_disc = float(d[d.addon_attached == 1].missing_disclosure.mean())

    g = d.groupby("fni_advisor_id").agg(
        eligible_offers=("deal_id", "size"),
        deals=("deal_id", "nunique"),
        attach=("addon_attached", "mean"),
        expected=("expected", "mean"),
        cancel=("cancelled_30d", "sum"),
        missing_disc=("missing_disclosure", "sum"),
        addons=("addon_attached", "sum"),
        financed=("financed", "mean"),
        used=("new_used", lambda x: (x == "Used").mean()),
        first_time=("first_time_buyer", "mean"),
        rural=("rural", "mean"),
        fni_gross=("fni_gross", "sum"),
    )
    g["cancel_rate"] = g.cancel / g.addons.clip(lower=1)
    g["missing_disc_rate"] = g.missing_disc / g.addons.clip(lower=1)

    # Raw attach Z vs group baseline
    g["z_raw"] = (g.attach - group_rate) / np.sqrt(group_rate * (1 - group_rate) / g.eligible_offers)
    g["p_raw"] = 2 * stats.norm.sf(np.abs(g.z_raw))
    g["p_raw_adj"] = holm(g.p_raw.values)

    # Conduct z-scores (G21): missing disclosures & 30d cancellations against group add-on baseline
    g["z_missing_disc"] = (g.missing_disc_rate - group_missing_disc) / np.sqrt(
        max(group_missing_disc * (1 - group_missing_disc), 1e-4) / g.addons.clip(lower=1)
    )
    g["z_cancel_30d"] = (g.cancel_rate - group_cancel) / np.sqrt(
        max(group_cancel * (1 - group_cancel), 1e-4) / g.addons.clip(lower=1)
    )

    g = g.join(eff.set_index("advisor_id"))
    g["p_adj"] = holm(g.p.values)
    g["flag_raw"] = (g.p_raw_adj < 0.05) & (g.z_raw > 0)
    g["excess_attach"] = (g.p_adj < 0.05) & (g.effect > 0)
    g["odds_ratio"] = np.exp(g.effect)

    # Holm-adjusted conduct test across advisors for one-sided excess missing disclosures or cancellations
    p_disc = stats.norm.sf(g.z_missing_disc.values)
    p_canc = stats.norm.sf(g.z_cancel_30d.values)
    g["p_conduct_disc_adj"] = holm(p_disc)
    g["p_conduct_canc_adj"] = holm(p_canc)
    g["conduct_bad"] = (g.p_conduct_disc_adj < 0.05) | (g.p_conduct_canc_adj < 0.05)

    # Weighted Composite Conduct Score (G21)
    g["composite_conduct_score"] = (
        COMPOSITE_WEIGHTS["excess_attach"] * np.clip(g.z, 0.0, None)
        + COMPOSITE_WEIGHTS["missing_disclosure"] * np.clip(g.z_missing_disc, 0.0, None)
        + COMPOSITE_WEIGHTS["cancel_30d"] * np.clip(g.z_cancel_30d, 0.0, None)
    ).round(2)

    # G19: Two-Axis Verdict Matrix
    def classify_verdict(r) -> str:
        if r.excess_attach and r.conduct_bad:
            return "conduct_review"
        if r.excess_attach and not r.conduct_bad:
            return "high_performer"
        if not r.excess_attach and r.conduct_bad:
            return "process_issue"
        return "no_action"

    g["verdict"] = [classify_verdict(r) for _, r in g.iterrows()]
    g["flag_controlled"] = g["verdict"] == "conduct_review"

    seg_defs = {
        "First-time buyers": d.first_time_buyer == 1,
        "Rural customers": d.rural == 1,
        "Age 60+": d.customer_age_band == "60+",
        "Cash buyers": d.financed == 0,
        "Everyone else": (d.first_time_buyer == 0) & (d.rural == 0) & (d.customer_age_band != "60+"),
    }

    advisors = []
    for aid, r in g.iterrows():
        dd = d[d.fni_advisor_id == aid]
        segs = []
        for name, mask in seg_defs.items():
            sub = dd[mask.loc[dd.index]]
            if len(sub) >= 10:
                segs.append({
                    "segment": name,
                    "deals": int(sub.deal_id.nunique()),
                    "actual": round(float(sub.addon_attached.mean() * 100), 1),
                    "expected": round(float(sub.expected.mean() * 100), 1),
                })
        sid = int(adv_meta.loc[aid, "store_id"])
        advisors.append({
            "advisor_id": aid,
            "name": adv_meta.loc[aid, "advisor_name"],
            "store_id": sid,
            "store": f"Store {sid} · {st.loc[sid, 'store_name']}",
            "tier": st.loc[sid, "tier"],
            "deals": int(r.deals),
            "eligible_offers": int(r.eligible_offers),
            "attach_pct": round(float(r.attach * 100), 1),
            "expected_pct": round(float(r.expected * 100), 1),
            "group_pct": round(float(group_rate * 100), 1),
            "z_raw": round(float(r.z_raw), 2),
            "z_controlled": round(float(r.z), 2),
            "z_missing_disc": round(float(r.z_missing_disc), 2),
            "z_cancel_30d": round(float(r.z_cancel_30d), 2),
            "composite_conduct_score": float(r.composite_conduct_score),
            "odds_ratio": round(float(r.odds_ratio), 2),
            "p_adj": float(r.p_adj),
            "p_raw_adj": float(r.p_raw_adj),
            "flag_raw": bool(r.flag_raw),
            "excess_attach": bool(r.excess_attach),
            "conduct_bad": bool(r.conduct_bad),
            "flag_controlled": bool(r.flag_controlled),
            "verdict": r.verdict,
            "verdict_label": VERDICT_LABELS[r.verdict],
            "cancel_rate_pct": round(float(r.cancel_rate * 100), 1),
            "missing_disclosure_pct": round(float(r.missing_disc_rate * 100), 1),
            "mix": {
                "financed": round(float(r.financed * 100)),
                "used": round(float(r.used * 100)),
                "first_time": round(float(r.first_time * 100)),
                "rural": round(float(r.rural * 100)),
            },
            "segments": segs,
        })
    adv_df = pd.DataFrame(advisors)

    cards = []
    # Prioritize conduct_review and process_issue; show high_performer distinctly if present
    actionable = adv_df[adv_df.verdict.isin(["conduct_review", "process_issue"])].sort_values(
        "composite_conduct_score", ascending=False
    )
    for a in actionable.to_dict(orient="records"):
        segs = sorted(a["segments"], key=lambda s: -(s["actual"] - s["expected"]))
        worst = [s for s in segs if s["segment"] != "Everyone else"][:2]
        other = next((s for s in segs if s["segment"] == "Everyone else"), None)
        targeted = other is not None and worst and (worst[0]["actual"] - worst[0]["expected"]) > 2 * max(1, other["actual"] - other["expected"])
        reasons = [
            f"Attaches on {a['attach_pct']:.0f}% of eligible product offers vs {a['expected_pct']:.0f}% expected for their exact buyer & loan mix."
        ]
        if targeted:
            reasons.append(
                "Excess concentrated with "
                + " and ".join(f"{s['segment'].lower()} ({s['actual']:.0f}% vs {s['expected']:.0f}% expected)" for s in worst)
                + f"; other buyers look normal ({other['actual']:.0f}% vs {other['expected']:.0f}%)."
            )
        else:
            reasons.append("High attach alongside elevated missing disclosures and early buyer cancellations.")
        reasons.append(
            f"{a['missing_disclosure_pct']:.0f}% of accepted add-ons lack a disclosure record (baseline {group_missing_disc * 100:.0f}%), and {a['cancel_rate_pct']:.0f}% cancel within 30 days (baseline {group_cancel * 100:.0f}%)."
        )
        hidden = not a["flag_raw"]
        cards.append({
            "id": f"fni-{a['advisor_id']}",
            "advisor_id": a["advisor_id"],
            "verdict": a["verdict"],
            "verdict_label": a["verdict_label"],
            "composite_conduct_score": a["composite_conduct_score"],
            "title": f"{a['verdict_label']}: {a['name']} ({a['advisor_id']}), {a['store']}",
            "headline": f"Conduct score {a['composite_conduct_score']:.1f} · {a['odds_ratio']:.1f}× peer attach odds with missing disclosures",
            "reasons": reasons,
            "hidden_in_raw_view": hidden,
            "raw_note": (
                f"Missed in the raw attach report: {a['attach_pct']:.0f}% looks near group {a['group_pct']:.0f}% because only {a['mix']['financed']}% take a loan."
                if hidden else "Also elevated on raw attach volume, corroborated here by disclosure gaps."
            ),
            "owner": "F&I compliance lead",
            "action": (
                "Audit recent vulnerable-buyer (first-time/rural) deal jackets for missing disclosures, re-confirm consent, and honour fee-free cancellation."
                if targeted else "Audit 20 recent deal jackets for missing disclosures and coaching on needs-based selling."
            ),
        })

    false_raw = adv_df[adv_df.flag_raw & ~adv_df.excess_attach].to_dict(orient="records")
    high_performers = adv_df[adv_df.verdict == "high_performer"].to_dict(orient="records")

    # G20: Holm-Bonferroni correction on vulnerable customer group tests
    raw_fair = []
    for k, lbl in [("first_time_buyer", "First-time buyers"), ("rural", "Rural customers"), ("age_60+", "Age 60+")]:
        raw_fair.append({"trait": lbl, "odds_ratio": round(float(np.exp(res.params[k])), 2), "p": float(res.pvalues[k])})
    p_adj_fair = holm(np.array([x["p"] for x in raw_fair]))
    fair = []
    for x, padj in zip(raw_fair, p_adj_fair):
        fair.append({**x, "p_adj": round(float(padj), 4), "significant": bool(padj < 0.05)})

    detect = {}
    months = pd.period_range("2026-01", "2026-11", freq="M")
    conduct_ids = adv_df[adv_df.flag_controlled].advisor_id.tolist()
    for aid in conduct_ids:
        detect[aid] = {"controlled": None, "raw": None}
    for p in months:
        dm = d[d.date <= p.end_time]
        try:
            _, e2, _ = fit_controlled(dm)
        except Exception:
            continue
        e2["p_adj"] = holm(e2.p.values)
        gr = dm.addon_attached.mean()
        g2 = dm.groupby("fni_advisor_id").addon_attached.agg(["mean", "size"])
        z2 = (g2["mean"] - gr) / np.sqrt(gr * (1 - gr) / g2["size"])
        p2 = holm(2 * stats.norm.sf(np.abs(z2.values)))
        rawflag = dict(zip(g2.index, (p2 < 0.05) & (z2.values > 0)))
        for aid in conduct_ids:
            row = e2[e2.advisor_id == aid]
            if detect[aid]["controlled"] is None and len(row) and row.p_adj.iloc[0] < 0.05 and row.effect.iloc[0] > 0:
                detect[aid]["controlled"] = str(p)
            if detect[aid]["raw"] is None and rawflag.get(aid, False):
                detect[aid]["raw"] = str(p)

    # Exposure computed strictly from confirmed Conduct Review advisors
    exposure = 0.0
    for aid in conduct_ids:
        dd = d[(d.fni_advisor_id == aid) & (d.addon_attached == 1)]
        excess = max(0.0, dd.cancelled_30d.mean() - group_cancel) * len(dd)
        exposure += excess * dd.fni_gross.mean()

    return {
        "model": {
            "type": "Deal-clustered Binomial GLM + Two-Axis Conduct Audit (Holm-adjusted)",
            "deals": int(d.deal_id.nunique()),
            "eligible_offers": int(len(d)),
            "advisors": int(len(g)),
            "controls": CONTROLS,
            "composite_weights": COMPOSITE_WEIGHTS,
            "regulatory_frame": "IRDAI fair-practice & mis-selling prevention guidelines on vulnerable customer groups",
        },
        "group_attach_pct": round(group_rate * 100, 1),
        "group_cancel_pct": round(group_cancel * 100, 1),
        "group_missing_disclosure_pct": round(group_missing_disc * 100, 1),
        "advisors": advisors,
        "cards": cards,
        "high_performers": [
            {
                "advisor_id": a["advisor_id"], "name": a["name"], "store": a["store"],
                "attach_pct": a["attach_pct"], "expected_pct": a["expected_pct"],
                "missing_disclosure_pct": a["missing_disclosure_pct"], "cancel_rate_pct": a["cancel_rate_pct"],
                "verdict_label": a["verdict_label"],
            }
            for a in high_performers
        ],
        "raw_false_flags": [
            {
                "advisor_id": a["advisor_id"], "name": a["name"], "store": a["store"],
                "attach_pct": a["attach_pct"], "expected_pct": a["expected_pct"], "mix": a["mix"],
            }
            for a in false_raw
        ],
        "fairness_traits": fair,
        "time_to_detect": detect,
        "chargeback_exposure_per_month": round(exposure / 12.0),
    }


if __name__ == "__main__":
    import json
    r = run()
    a = pd.DataFrame(r["advisors"])
    print(a[["advisor_id", "attach_pct", "z_raw", "z_controlled", "z_missing_disc", "z_cancel_30d", "composite_conduct_score", "verdict"]].sort_values("composite_conduct_score", ascending=False).head(8).to_string(index=False))
    print("FAIRNESS:", json.dumps(r["fairness_traits"], indent=1))
    print("HIGH PERFORMERS:", r["high_performers"])
    print("EXPOSURE/MO:", r["chargeback_exposure_per_month"])
