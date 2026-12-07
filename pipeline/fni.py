"""
2.4 F&I compliance & fairness auditor (Dataset C).

- Evaluates eligible F&I product offers (deal JOIN fi_product WHERE eligible = 1),
  matching fi_cohort denominators rather than raw deal counts.
- Controlled view: Binomial GLM with product indicator, customer/vehicle controls,
  and advisor fixed effects (deal-clustered SEs), comparing each advisor against
  same-tier peers (Metro vs Tier-2/3) with Holm-Bonferroni adjustment.
- Corroborates statistical flags with missing disclosure evidence
  (accepted without disclosure_recorded) and 30-day cancellations.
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


def load_eligible_offers() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = query("""
        SELECT d.id AS deal_id, d.store_id, d.advisor_id AS fni_advisor_id,
               d.delivered_on AS date, d.new_used, d.vehicle_segment, d.price_lakh,
               d.financed, d.first_time_buyer, d.rural, d.customer_age_band,
               f.product, f.offered, f.accepted AS addon_attached,
               f.disclosure_recorded, f.fni_gross, f.cancelled_on
        FROM deal d
        JOIN fi_product f ON f.deal_id = d.id
        WHERE f.eligible = 1
    """, dates=("date", "cancelled_on"))
    df["missing_disclosure"] = ((df.addon_attached == 1) & df.disclosure_recorded.isna()).astype(int)
    df["cancelled_30d"] = df.cancelled_on.notna().astype(int)
    adv = query("SELECT id AS advisor_id, store_id, advisor_name FROM advisor")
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


def run():
    d, adv_meta_df = load_eligible_offers()
    adv_meta = adv_meta_df.set_index("advisor_id")
    st = stores().set_index("store_id")

    res, eff, expected = fit_controlled(d)
    d["expected"] = expected

    group_rate = d.addon_attached.mean()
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

    # Raw view vs group eligible attach rate
    g["z_raw"] = (g.attach - group_rate) / np.sqrt(group_rate * (1 - group_rate) / g.eligible_offers)
    g["p_raw"] = 2 * stats.norm.sf(np.abs(g.z_raw))
    g["p_raw_adj"] = holm(g.p_raw.values)

    g = g.join(eff.set_index("advisor_id"))
    g["p_adj"] = holm(g.p.values)
    g["flag_raw"] = (g.p_raw_adj < 0.05) & (g.z_raw > 0)
    g["flag_controlled"] = (g.p_adj < 0.05) & (g.effect > 0)
    g["odds_ratio"] = np.exp(g.effect)

    seg_defs = {
        "First-time buyers": d.first_time_buyer == 1,
        "Rural customers": d.rural == 1,
        "Age 60+": d.customer_age_band == "60+",
        "Cash buyers": d.financed == 0,
        "Everyone else": (d.first_time_buyer == 0) & (d.rural == 0) & (d.customer_age_band != "60+"),
    }
    group_cancel = d[d.addon_attached == 1].cancelled_30d.mean()
    group_missing_disc = d[d.addon_attached == 1].missing_disclosure.mean()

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
            "odds_ratio": round(float(r.odds_ratio), 2),
            "p_adj": float(r.p_adj),
            "p_raw_adj": float(r.p_raw_adj),
            "flag_raw": bool(r.flag_raw),
            "flag_controlled": bool(r.flag_controlled),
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
    for a in adv_df[adv_df.flag_controlled].sort_values("z_controlled", ascending=False).to_dict(orient="records"):
        segs = sorted(a["segments"], key=lambda s: -(s["actual"] - s["expected"]))
        worst = [s for s in segs if s["segment"] != "Everyone else"][:2]
        other = next((s for s in segs if s["segment"] == "Everyone else"), None)
        targeted = other is not None and worst and (worst[0]["actual"] - worst[0]["expected"]) > 2 * max(1, other["actual"] - other["expected"])
        reasons = [
            f"Attaches on {a['attach_pct']:.0f}% of eligible product offers; for the customers and products they served, {a['expected_pct']:.0f}% would be normal."
        ]
        if targeted:
            reasons.append(
                "The excess sits with "
                + " and ".join(f"{s['segment'].lower()} ({s['actual']:.0f}% vs {s['expected']:.0f}% expected)" for s in worst)
                + f"; other customers look normal ({other['actual']:.0f}% vs {other['expected']:.0f}%)."
            )
        else:
            reasons.append("The excess is spread across customer types, not isolated to one group.")
        reasons.append(
            f"{a['missing_disclosure_pct']:.0f}% of accepted add-ons lack a disclosure record (group {group_missing_disc * 100:.0f}%), and {a['cancel_rate_pct']:.0f}% are cancelled (group {group_cancel * 100:.0f}%)."
        )
        hidden = not a["flag_raw"]
        cards.append({
            "id": f"fni-{a['advisor_id']}",
            "advisor_id": a["advisor_id"],
            "title": f"Review {a['name']} ({a['advisor_id']}), {a['store']}",
            "headline": f"{a['odds_ratio']:.1f}× the add-on odds of an average peer advisor with the same eligible mix",
            "reasons": reasons,
            "hidden_in_raw_view": hidden,
            "raw_note": (
                f"A raw view misses this: {a['attach_pct']:.0f}% looks close to the group's {a['group_pct']:.0f}%. "
                f"But only {a['mix']['financed']}% of their buyers take a loan and {a['mix']['used']}% buy used, customers who rarely take add-ons."
                if hidden else "Visible in the raw view too."
            ),
            "owner": "F&I compliance lead",
            "action": (
                "Review recent first-time and rural buyer deal jackets for missing disclosures, re-confirm consent, and offer cancellation where unclear."
                if targeted else "Audit 20 recent deal jackets for missing disclosures and consent; coach on needs-based selling."
            ),
        })

    false_raw = adv_df[adv_df.flag_raw & ~adv_df.flag_controlled].to_dict(orient="records")

    fair = []
    for k, lbl in [("first_time_buyer", "First-time buyers"), ("rural", "Rural customers"), ("age_60+", "Age 60+")]:
        fair.append({"trait": lbl, "odds_ratio": round(float(np.exp(res.params[k])), 2), "p": float(res.pvalues[k])})

    detect = {}
    months = pd.period_range("2026-01", "2026-11", freq="M")
    flagged_ids = adv_df[adv_df.flag_controlled].advisor_id.tolist()
    for aid in flagged_ids:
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
        for aid in flagged_ids:
            row = e2[e2.advisor_id == aid]
            if detect[aid]["controlled"] is None and len(row) and row.p_adj.iloc[0] < 0.05 and row.effect.iloc[0] > 0:
                detect[aid]["controlled"] = str(p)
            if detect[aid]["raw"] is None and rawflag.get(aid, False):
                detect[aid]["raw"] = str(p)

    exposure = 0.0
    for aid in flagged_ids:
        dd = d[(d.fni_advisor_id == aid) & (d.addon_attached == 1)]
        excess = max(0.0, dd.cancelled_30d.mean() - group_cancel) * len(dd)
        exposure += excess * dd.fni_gross.mean()

    return {
        "model": {
            "type": "Deal-clustered Binomial GLM on eligible products, advisor fixed effects, Holm-adjusted",
            "deals": int(d.deal_id.nunique()),
            "eligible_offers": int(len(d)),
            "advisors": int(len(g)),
            "controls": CONTROLS,
        },
        "group_attach_pct": round(float(group_rate * 100), 1),
        "group_cancel_pct": round(float(group_cancel * 100), 1),
        "group_missing_disclosure_pct": round(float(group_missing_disc * 100), 1),
        "advisors": advisors,
        "cards": cards,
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
    print(a[["advisor_id", "deals", "attach_pct", "expected_pct", "z_raw", "z_controlled", "flag_raw", "flag_controlled", "missing_disclosure_pct", "cancel_rate_pct"]].to_string(index=False))
    print("CARDS:", json.dumps(r["cards"], indent=1))
    print("RAW FALSE FLAGS:", r["raw_false_flags"])
    print("TIME TO DETECT:", r["time_to_detect"])
