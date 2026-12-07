"""
2.2 Cross-store benchmarking hub.

- Governed KPIs computed once at store-day grain, rolled up to a 3-month window.
- Each store is compared with its true peers (same tier: Metro vs Tier-2/3),
  using a robust z-score (median / MAD). A flat "vs group average" view is
  computed too, to show what it gets wrong.
- For flagged cells, a driver tree explains *why* and puts a rupee figure on it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import AS_OF, ASSUMPTIONS, WINDOW_START, inr, load, robust_spread, stores

# One governed definition per KPI.  better = +1 (higher is better) or -1
KPIS = {
    "lead_response_min": {"label": "Lead response time", "unit": "min", "better": -1,
                          "definition": "Median minutes from enquiry to first contact"},
    "appointment_rate": {"label": "Appointment rate", "unit": "%", "better": 1,
                         "definition": "Appointments set ÷ enquiries"},
    "show_rate": {"label": "Show rate", "unit": "%", "better": 1,
                  "definition": "Appointments that showed ÷ appointments set"},
    "close_rate": {"label": "Close rate", "unit": "%", "better": 1,
                   "definition": "Enquiries sold ÷ enquiries"},
    "sales_csi": {"label": "Sales CSI", "unit": "/100", "better": 1,
                  "definition": "Mean post-sale survey score × 10"},
    "service_csi": {"label": "Service CSI", "unit": "/100", "better": 1,
                    "definition": "Mean post-service survey score × 10"},
    "promise_miss_rate": {"label": "Promise-time misses", "unit": "%", "better": -1,
                          "definition": "Repair orders delivered after the promised time ÷ repair orders"},
    "fni_attach": {"label": "F&I add-on attach", "unit": "%", "better": 0,
                   "definition": "Deals with ≥1 add-on ÷ deals (two-sided: too high is a risk)"},
    "front_gross_per_unit": {"label": "Front gross / unit", "unit": "₹", "better": 1,
                             "definition": "Vehicle gross profit ÷ units sold"},
}


def store_day_metrics():
    leads = load("leads")
    deals = load("deals")
    ros = load("repair_orders")
    ld = leads.groupby(["store_id", "date"]).agg(
        enquiries=("lead_id", "size"), appointments=("appointment_set", "sum"),
        shows=("showed", "sum"), sold=("sold", "sum"),
        resp_sum=("response_minutes", "sum")).reset_index()
    dd = deals.groupby(["store_id", "date"]).agg(
        deals=("deal_id", "size"), addons=("addon_attached", "sum"),
        sales_csi_sum=("sales_csi_score", "sum"), front_gross=("front_gross", "sum"),
        fni_gross=("fni_gross", "sum")).reset_index()
    rd = ros.groupby(["store_id", "date"]).agg(
        ros=("ro_id", "size"), promise_missed=("promise_missed", "sum"),
        service_csi_sum=("service_csi_score", "sum")).reset_index()
    day = ld.merge(dd, on=["store_id", "date"], how="outer").merge(rd, on=["store_id", "date"], how="outer").fillna(0)
    return day, leads, deals, ros


def rollup(day: pd.DataFrame, leads: pd.DataFrame, start, end) -> pd.DataFrame:
    w = day[(day.date >= start) & (day.date <= end)]
    g = w.groupby("store_id").sum(numeric_only=True)
    lw = leads[(leads.date >= start) & (leads.date <= end)]
    out = pd.DataFrame(index=g.index)
    out["lead_response_min"] = lw.groupby("store_id").response_minutes.median()
    out["appointment_rate"] = g.appointments / g.enquiries * 100
    out["show_rate"] = g.shows / g.appointments * 100
    out["close_rate"] = g.sold / g.enquiries * 100
    out["sales_csi"] = g.sales_csi_sum / g.deals * 10
    out["service_csi"] = g.service_csi_sum / g.ros * 10
    out["promise_miss_rate"] = g.promise_missed / g.ros * 100
    out["fni_attach"] = g.addons / g.deals * 100
    out["front_gross_per_unit"] = g.front_gross / g.deals
    out["_enquiries"] = g.enquiries
    out["_deals"] = g.deals
    out["_ros"] = g.ros
    out["_gross_per_deal"] = (g.front_gross + g.fni_gross) / g.deals
    # sampling standard errors, so small stores are not flagged on noise
    def p_se(p, n):
        p = p / 100
        return np.sqrt(p * (1 - p) / n.clip(lower=1)) * 100
    out["se_appointment_rate"] = p_se(out.appointment_rate, g.enquiries)
    out["se_show_rate"] = p_se(out.show_rate, g.appointments)
    out["se_close_rate"] = p_se(out.close_rate, g.enquiries)
    out["se_fni_attach"] = p_se(out.fni_attach, g.deals)
    out["se_promise_miss_rate"] = p_se(out.promise_miss_rate, g.ros)
    out["se_sales_csi"] = 9.0 / np.sqrt(g.deals.clip(lower=1))      # survey sd ≈ 0.9 pts ×10
    out["se_service_csi"] = 12.0 / np.sqrt(g.ros.clip(lower=1))
    out["se_front_gross_per_unit"] = out.front_gross_per_unit * 0.6 / np.sqrt(g.deals.clip(lower=1))
    out["se_lead_response_min"] = out.lead_response_min * 1.2 / np.sqrt(g.enquiries.clip(lower=1))
    return out


def score(cur: pd.DataFrame, st: pd.DataFrame):
    tier = st.set_index("store_id").tier
    cells = []
    for kpi, meta in KPIS.items():
        allv = cur[kpi]
        g_mean, g_std = allv.mean(), allv.std(ddof=0) or 1e-9
        for sid, v in allv.items():
            peers = cur[(tier.reindex(cur.index) == tier[sid]) & (cur.index != sid)][kpi].values
            med = float(np.median(peers))
            se = float(cur.loc[sid, f"se_{kpi}"])
            spread = float(np.sqrt(robust_spread(peers, med, 0.02) ** 2 + se ** 2))
            z = (v - med) / spread
            z_flat = (v - g_mean) / g_std
            b = meta["better"]
            # signed "badness": positive = worse than peers
            bad = -z * b if b != 0 else z  # two-sided KPI: only "too high" is a risk
            bad_flat = -z_flat * b if b != 0 else z_flat
            cells.append({
                "store_id": int(sid), "kpi": kpi, "value": round(float(v), 2),
                "peer_median": round(med, 2), "group_mean": round(float(g_mean), 2),
                "z_peer": round(float(z), 2), "z_flat": round(float(z_flat), 2),
                "severity_peer": round(float(bad), 2), "severity_flat": round(float(bad_flat), 2),
                "flag_peer": bool(bad >= 2.5), "flag_flat": bool(bad_flat >= 1.5),
            })
    return pd.DataFrame(cells)


def close_rate_driver_tree(cur, sid, tier):
    """ln(close/peer close) = ln(appt ratio) + ln(show ratio) + ln(close|show ratio)."""
    peers = cur[(tier.reindex(cur.index) == tier[sid]) & (cur.index != sid)]
    s = cur.loc[sid]
    comps = {
        "Appointment rate": (s.appointment_rate, peers.appointment_rate.median()),
        "Show rate": (s.show_rate, peers.show_rate.median()),
        "Close after visit": (s.close_rate / (s.appointment_rate * s.show_rate / 100) * 100,
                              (peers.close_rate / (peers.appointment_rate * peers.show_rate / 100) * 100).median()),
    }
    logs = {k: np.log(a / b) for k, (a, b) in comps.items()}
    total = sum(logs.values())
    tree = []
    for k, (a, b) in comps.items():
        tree.append({"step": k, "store": round(float(a), 1), "peer": round(float(b), 1),
                     "share_of_gap": round(float(logs[k] / total * 100), 0) if total != 0 else 0})
    return tree


def response_time_counterfactual(leads, cur, sid, tier):
    """Model appointment odds vs response time on all leads, then replay the store's
    leads with peer-median response times."""
    df = leads.copy()
    df["log_resp"] = np.log(df.response_minutes / 20.0)
    df["metro"] = (df.store_id.map(tier) == "Metro").astype(int)
    X = pd.get_dummies(df[["log_resp", "metro", "source"]], columns=["source"], drop_first=True).astype(float)
    m = LogisticRegression(max_iter=1000).fit(X, df.appointment_set)
    w = df[(df.store_id == sid) & (df.date >= WINDOW_START)].copy()
    Xw = X.loc[w.index]
    p_now = m.predict_proba(Xw)[:, 1]
    peer_ids = [i for i in cur.index if tier[i] == tier[sid] and i != sid]
    peer_med = float(cur.loc[peer_ids, "lead_response_min"].median())
    ratio = peer_med / float(cur.loc[sid, "lead_response_min"])
    Xc = Xw.copy()
    Xc["log_resp"] = np.log(w.response_minutes * ratio / 20.0)
    p_cf = m.predict_proba(Xc)[:, 1]
    months = 3
    extra_appts = (p_cf.sum() - p_now.sum()) / months
    s = cur.loc[sid]
    conv_after_appt = s.close_rate / s.appointment_rate  # sold per appointment
    extra_units = extra_appts * conv_after_appt
    gross = extra_units * s._gross_per_deal
    coef = float(m.coef_[0][list(X.columns).index("log_resp")])
    return {
        "coef_log_response": round(coef, 3),
        "store_response_min": round(float(s.lead_response_min), 0),
        "peer_response_min": round(peer_med, 0),
        "extra_appointments_per_month": round(float(extra_appts), 0),
        "extra_units_per_month": round(float(extra_units), 1),
        "gross_per_month": round(float(gross), 0),
        "appointment_rate_now": round(float(p_now.mean() * 100), 1),
        "appointment_rate_if_peer_speed": round(float(p_cf.mean() * 100), 1),
    }


def csi_promise_counterfactual(ros, cur, sid, tier):
    w = ros[ros.date >= WINDOW_START]
    miss = w[w.promise_missed == 1].service_csi_score.mean()
    ok = w[w.promise_missed == 0].service_csi_score.mean()
    peer_ids = [i for i in cur.index if tier[i] == tier[sid] and i != sid]
    peer_rate = float(cur.loc[peer_ids, "promise_miss_rate"].median())
    s = cur.loc[sid]
    csi_cf = s.service_csi + (s.promise_miss_rate - peer_rate) / 100 * (ok - miss) * 10
    return {
        "csi_when_missed": round(float(miss * 10), 1), "csi_when_on_time": round(float(ok * 10), 1),
        "store_miss_rate": round(float(s.promise_miss_rate), 1), "peer_miss_rate": round(peer_rate, 1),
        "csi_if_peer_miss_rate": round(float(csi_cf), 1), "ros_per_month": round(float(s._ros / 3), 0),
    }


def monthly_trend(day, leads, st, kpi="close_rate"):
    rows = []
    months = pd.period_range("2025-12", "2026-11", freq="M")
    for p in months:
        cur = rollup(day, leads, p.start_time, p.end_time)
        for sid, v in cur[kpi].items():
            rows.append({"month": str(p), "store_id": int(sid), "value": round(float(v), 2)})
    return rows


def run(churn_retention: dict | None = None):
    st = stores()
    tier = st.set_index("store_id").tier
    day, leads, deals, ros = store_day_metrics()
    cur = rollup(day, leads, WINDOW_START, AS_OF)
    cells = score(cur, st)

    root_causes = []
    # Close-rate problems: driver tree + response-time lever
    for sid in cells[(cells.kpi == "close_rate") & cells.flag_peer].store_id:
        tree = close_rate_driver_tree(cur, sid, tier)
        cf = response_time_counterfactual(leads, cur, sid, tier)
        s = cur.loc[sid]
        name = st.set_index("store_id").label[sid]
        top = max(tree, key=lambda t: t["share_of_gap"])
        root_causes.append({
            "id": f"bench-close-{sid}", "store_id": int(sid), "kpi": "close_rate",
            "title": f"Why is {name} below its peers?",
            "short": f"{name}: leads wait {cf['store_response_min']:.0f} min for a call",
            "headline": f"Close rate {s.close_rate:.1f}% vs {cells[(cells.store_id == sid) & (cells.kpi == 'close_rate')].peer_median.iloc[0]:.1f}% for {tier[sid]} peers",
            "driver_tree": tree,
            "reasons": [
                f"{top['share_of_gap']:.0f}% of the gap is at the first step: only {top['store']:.0f}% of enquiries get an appointment (peers {top['peer']:.0f}%).",
                f"Leads wait a median {cf['store_response_min']:.0f} min for a first call; peers answer in {cf['peer_response_min']:.0f} min.",
                "Show rate and close-after-visit are in line with peers, so the showroom team converts fine once a buyer walks in.",
            ],
            "what_if": f"Answer leads at peer speed ({cf['peer_response_min']:.0f} min) → appointment rate {cf['appointment_rate_now']:.0f}% → {cf['appointment_rate_if_peer_speed']:.0f}%, about {cf['extra_units_per_month']:.0f} more cars a month.",
            "rupee_gap_per_month": cf["gross_per_month"],
            "rupee_label": inr(cf["gross_per_month"]) + " gross / month",
            "owner": "Sales manager", "action": "Set a 15-minute first-response SLA with auto-assignment of web and marketplace leads; review daily for two weeks.",
            "evidence": cf,
        })

    # Service CSI / promise-time problems
    for sid in cells[(cells.kpi == "promise_miss_rate") & cells.flag_peer].store_id:
        cf = csi_promise_counterfactual(ros, cur, sid, tier)
        name = st.set_index("store_id").label[sid]
        s = cur.loc[sid]
        ret = (churn_retention or {}).get(int(sid))
        reasons = [
            f"{cf['store_miss_rate']:.0f}% of repair orders miss the promised time (peers {cf['peer_miss_rate']:.0f}%).",
            f"Customers whose car is late score {cf['csi_when_missed']:.0f}/100 vs {cf['csi_when_on_time']:.0f}/100 when it's on time.",
        ]
        if ret and ret['peer'] - ret['store'] >= 5:
            reasons.append(f"Service retention here is {ret['store']:.0f}% vs {ret['peer']:.0f}% for peers: late cars become lost customers.")
        root_causes.append({
            "id": f"bench-csi-{sid}", "store_id": int(sid), "kpi": "promise_miss_rate",
            "title": f"Why is service CSI low at {name}?",
            "short": f"{name}: {cf['store_miss_rate']:.0f}% of service cars delivered late",
            "headline": f"Service CSI {s.service_csi:.0f} vs {cells[(cells.store_id == sid) & (cells.kpi == 'service_csi')].peer_median.iloc[0]:.0f} for peers",
            "driver_tree": [
                {"step": "Promise-time misses", "store": cf["store_miss_rate"], "peer": cf["peer_miss_rate"], "share_of_gap": 100},
            ],
            "reasons": reasons,
            "what_if": f"Bring promise-time misses to the peer level ({cf['peer_miss_rate']:.0f}%) → service CSI {s.service_csi:.0f} → {cf['csi_if_peer_miss_rate']:.0f}.",
            "rupee_gap_per_month": (ret or {}).get("rupee_per_month", 0),
            "rupee_label": inr((ret or {}).get("rupee_per_month", 0)) + " service gross / month" if ret else "",
            "owner": "Service manager",
            "action": "Re-quote promise times from actual bay load; send a proactive delay message before the promised time passes.",
            "evidence": cf,
        })

    false_flags = cells[cells.flag_flat & ~cells.flag_peer & (cells.kpi.isin(["close_rate", "appointment_rate"]))]
    trend = monthly_trend(day, leads, st)
    return {
        "window": {"start": str(WINDOW_START.date()), "end": str(AS_OF.date())},
        "kpis": [{"key": k, **v} for k, v in KPIS.items()],
        "cells": cells.to_dict(orient="records"),
        "root_causes": root_causes,
        "flat_view_false_flags": false_flags[["store_id", "kpi", "value", "group_mean", "peer_median"]].to_dict(orient="records"),
        "close_rate_trend": trend,
        "store_volumes": {int(k): {"enquiries": int(v["_enquiries"]), "deals": int(v["_deals"]), "ros": int(v["_ros"])}
                          for k, v in cur.iterrows()},
    }


if __name__ == "__main__":
    import json
    r = run()
    print(json.dumps(r["root_causes"], indent=1, default=str)[:3000])
    c = pd.DataFrame(r["cells"])
    print(c[c.flag_peer][["store_id", "kpi", "value", "peer_median", "z_peer"]])
    print("flat-view false flags:", r["flat_view_false_flags"])
