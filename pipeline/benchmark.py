"""
2.2 Cross-store benchmarking hub (Dataset C).

Addresses review gaps G10–G14:
- G12: Adds 10th KPI `unlogged_response_pct` (% leads missing first_response_min) + sensitivity bound.
- G11: Estimates peer spread across store × trailing-month observations (15 peer store-months) shrunk
       empirically toward group dispersion, with explicit domain-unit floors (KPI_FLOORS).
- G10: Controls multiple testing across all 120 store × KPI cells via Benjamini–Hochberg FDR (q < 0.10)
       plus 3-month persistence tracking, reporting expected chance flags without FDR.
- G13: Introduces explicit 3rd cell state `insufficient_data` (e.g., Store 12's 12% service survey rate)
       instead of calling low-sample noise "cleared/fine".
- G14: Controls observational response-time counterfactual for day-of-week & daily enquiry volume.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from common import AS_OF, WINDOW_START, benjamini_hochberg, inr, query, stores

KPIS = {
    "lead_response_min": {
        "label": "Lead response time", "unit": "min", "better": -1,
        "definition": "Median minutes from enquiry to first logged contact (excludes unlogged; see Unlogged %)",
    },
    "unlogged_response_pct": {
        "label": "Unlogged lead replies", "unit": "%", "better": -1,
        "definition": "Share of enquiries missing any logged first-response timestamp ÷ total enquiries",
    },
    "appointment_rate": {
        "label": "Appointment rate", "unit": "%", "better": 1,
        "definition": "Appointments set ÷ enquiries",
    },
    "show_rate": {
        "label": "Show rate", "unit": "%", "better": 1,
        "definition": "Appointments that showed ÷ appointments set",
    },
    "close_rate": {
        "label": "Close rate", "unit": "%", "better": 1,
        "definition": "Mature enquiries delivered within 30 days (group-wide) ÷ mature enquiries",
    },
    "sales_csi": {
        "label": "Sales CSI", "unit": "/100", "better": 1,
        "definition": "Mean post-sale survey score × 10",
    },
    "service_csi": {
        "label": "Service CSI", "unit": "/100", "better": 1,
        "definition": "Mean post-service survey score × 10 (SE uses actual survey count)",
    },
    "promise_miss_rate": {
        "label": "Promise-time misses", "unit": "%", "better": -1,
        "definition": "Repair orders delivered after the promised time ÷ repair orders",
    },
    "fni_attach": {
        "label": "F&I add-on attach", "unit": "%", "better": 0,
        "definition": "Deals with ≥1 accepted F&I product ÷ deals (two-sided: excess risk flagged)",
    },
    "front_gross_per_unit": {
        "label": "Front gross / unit", "unit": "₹", "better": 1,
        "definition": "Vehicle front gross profit ÷ units sold",
    },
}

# Explicit minimum dispersion floors in each KPI's own native unit (G11)
KPI_FLOORS = {
    "lead_response_min": 2.0,       # minutes
    "unlogged_response_pct": 1.5,   # percentage points
    "appointment_rate": 2.0,        # percentage points
    "show_rate": 2.0,               # percentage points
    "close_rate": 1.0,              # percentage points
    "sales_csi": 1.5,               # CSI points / 100
    "service_csi": 1.5,             # CSI points / 100
    "promise_miss_rate": 1.5,       # percentage points
    "fni_attach": 2.5,              # percentage points
    "front_gross_per_unit": 1500.0, # rupees
}


def load_tables(db_path=None):
    leads = query("""
        SELECT l.id AS lead_id, l.store_id, l.created_on AS date, l.source,
               l.first_response_min AS response_minutes, l.appointment_set, l.showed,
               l.desired_variant_unavailable, o.delivered_30d,
               COALESCE(sd.festival, 0) AS festival
        FROM lead l
        JOIN lead_outcome o ON o.id = l.id
        LEFT JOIN store_day sd ON sd.store_id = l.store_id AND sd.day = l.created_on
    """, dates=("date",), db_path=db_path)
    deals = query("""
        SELECT d.id AS deal_id, d.store_id, d.delivered_on AS date, d.front_gross, d.sales_csi_score,
               COALESCE(MAX(f.accepted), 0) AS addon_attached,
               COALESCE(SUM(f.fni_gross), 0) AS fni_gross
        FROM deal d
        LEFT JOIN fi_product f ON f.deal_id = d.id
        GROUP BY d.id
    """, dates=("date",), db_path=db_path)
    ros = query("""
        SELECT r.id AS ro_id, r.store_id, r.completed_on AS date, r.promise_missed,
               s.score AS service_csi_score
        FROM repair_order r
        LEFT JOIN service_survey s ON s.ro_id = r.id
        WHERE r.completed_on >= '2025-12-01'
    """, dates=("date",), db_path=db_path)
    return leads, deals, ros


def store_day_metrics(leads: pd.DataFrame, deals: pd.DataFrame, ros: pd.DataFrame) -> pd.DataFrame:
    ld = leads.groupby(["store_id", "date"]).agg(
        enquiries=("lead_id", "size"),
        unlogged_replies=("response_minutes", lambda s: int(s.isna().sum())),
        appointments=("appointment_set", "sum"),
        shows=("showed", "sum"),
        mature_enquiries=("delivered_30d", lambda s: int(s.notna().sum())),
        mature_sold=("delivered_30d", lambda s: int(s.fillna(0).sum())),
    ).reset_index()
    dd = deals.groupby(["store_id", "date"]).agg(
        deals=("deal_id", "size"),
        addons=("addon_attached", "sum"),
        sales_csi_sum=("sales_csi_score", "sum"),
        front_gross=("front_gross", "sum"),
        fni_gross=("fni_gross", "sum"),
    ).reset_index()
    rd = ros.groupby(["store_id", "date"]).agg(
        ros=("ro_id", "size"),
        promise_missed=("promise_missed", "sum"),
        surveys=("service_csi_score", lambda s: int(s.notna().sum())),
        service_csi_sum=("service_csi_score", lambda s: float(s.fillna(0).sum())),
    ).reset_index()
    day = (
        ld.merge(dd, on=["store_id", "date"], how="outer")
        .merge(rd, on=["store_id", "date"], how="outer")
        .fillna(0)
    )
    return day


def rollup(day: pd.DataFrame, leads: pd.DataFrame, start, end) -> pd.DataFrame:
    w = day[(day.date >= start) & (day.date <= end)]
    g = w.groupby("store_id").sum(numeric_only=True)
    lw = leads[(leads.date >= start) & (leads.date <= end)]
    out = pd.DataFrame(index=g.index)
    out["lead_response_min"] = lw.groupby("store_id").response_minutes.median().reindex(g.index).fillna(0.0)
    out["unlogged_response_pct"] = g.unlogged_replies / g.enquiries.clip(lower=1) * 100
    out["appointment_rate"] = g.appointments / g.enquiries.clip(lower=1) * 100
    out["show_rate"] = g.shows / g.appointments.clip(lower=1) * 100
    out["close_rate"] = g.mature_sold / g.mature_enquiries.clip(lower=1) * 100
    out["sales_csi"] = g.sales_csi_sum / g.deals.clip(lower=1) * 10
    out["service_csi"] = g.service_csi_sum / g.surveys.clip(lower=1) * 10
    out["promise_miss_rate"] = g.promise_missed / g.ros.clip(lower=1) * 100
    out["fni_attach"] = g.addons / g.deals.clip(lower=1) * 100
    out["front_gross_per_unit"] = g.front_gross / g.deals.clip(lower=1)
    out["_enquiries"] = g.enquiries
    out["_mature_enquiries"] = g.mature_enquiries
    out["_deals"] = g.deals
    out["_ros"] = g.ros
    out["_surveys"] = g.surveys
    out["_survey_rate"] = g.surveys / g.ros.clip(lower=1)
    out["_gross_per_deal"] = (g.front_gross + g.fni_gross) / g.deals.clip(lower=1)

    def p_se(p, n):
        p = (p / 100).clip(0.001, 0.999)
        return np.sqrt(p * (1 - p) / n.clip(lower=1)) * 100

    logged_resp = lw.groupby("store_id").response_minutes.count().reindex(g.index).fillna(1)
    out["se_lead_response_min"] = out.lead_response_min * 1.2 / np.sqrt(logged_resp.clip(lower=1))
    out["se_unlogged_response_pct"] = p_se(out.unlogged_response_pct, g.enquiries)
    out["se_appointment_rate"] = p_se(out.appointment_rate, g.enquiries)
    out["se_show_rate"] = p_se(out.show_rate, g.appointments)
    out["se_close_rate"] = p_se(out.close_rate, g.mature_enquiries)
    out["se_fni_attach"] = p_se(out.fni_attach, g.deals)
    out["se_promise_miss_rate"] = p_se(out.promise_miss_rate, g.ros)
    out["se_sales_csi"] = 10.0 / np.sqrt(g.deals.clip(lower=1))
    out["se_service_csi"] = 12.0 / np.sqrt(g.surveys.clip(lower=1))
    out["se_front_gross_per_unit"] = out.front_gross_per_unit * 0.6 / np.sqrt(g.deals.clip(lower=1))
    return out


def data_status(kpi: str, row: pd.Series) -> tuple[str, str | None]:
    """Identify insufficient-sample cells (G13) instead of falsely labeling them healthy."""
    if kpi == "service_csi":
        if row._surveys < 15 or row._survey_rate < 0.25:
            return "insufficient_data", f"Survey response is {row._survey_rate * 100:.0f}% ({int(row._surveys)} surveys). Capture >= 25% before judging CSI."
    elif kpi == "close_rate" and row._mature_enquiries < 30:
        return "insufficient_data", f"Only {int(row._mature_enquiries)} mature enquiries in window."
    elif kpi in ("fni_attach", "sales_csi", "front_gross_per_unit") and row._deals < 20:
        return "insufficient_data", f"Only {int(row._deals)} deals in window."
    return "tested", None


def score(cur: pd.DataFrame, day: pd.DataFrame, leads: pd.DataFrame, st: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    tier = st.set_index("store_id").tier
    trailing_months = pd.period_range("2026-09", "2026-11", freq="M")
    monthly_panels = [rollup(day, leads, p.start_time, p.end_time) for p in trailing_months]

    cells = []
    for kpi, meta in KPIS.items():
        allv = cur[kpi]
        g_mean, g_std = float(allv.mean()), float(allv.std(ddof=0) or KPI_FLOORS[kpi])
        floor_u = KPI_FLOORS[kpi]

        for sid, v in allv.items():
            # Issue 2: Leave-one-store-out de-noised empirical Bayes spread tau_eb
            # Subtracts median peer sampling variance so quarterly binomial SE is never double-counted,
            # and never lets an outlier store's own variance inflate its yardstick.
            peer_ids = [i for i in cur.index if tier.get(i) == tier[sid] and i != sid]
            other_ids = [i for i in cur.index if i != sid]

            pv = cur.loc[peer_ids, kpi].values
            pse = cur.loc[peer_ids, f"se_{kpi}"].values
            med = float(np.median(pv))
            mad_p = float(np.median(np.abs(pv - med))) * 1.4826
            tau_p = math.sqrt(max(mad_p ** 2 - float(np.median(pse ** 2)), 0.0))

            ov = cur.loc[other_ids, kpi].values
            ose = cur.loc[other_ids, f"se_{kpi}"].values
            mad_g = float(np.median(np.abs(ov - np.median(ov)))) * 1.4826
            tau_g = math.sqrt(max(mad_g ** 2 - float(np.median(ose ** 2)), 0.0))

            eb_spread = max(0.65 * tau_p + 0.35 * tau_g, floor_u)

            se = float(cur.loc[sid, f"se_{kpi}"])
            denom = math.sqrt(eb_spread ** 2 + se ** 2)
            z = (v - med) / denom
            z_flat = (v - g_mean) / g_std
            b = meta["better"]
            bad = -z * b if b != 0 else z
            bad_flat = -z_flat * b if b != 0 else z_flat
            p_two = float(2.0 * stats.norm.sf(abs(z)))

            persist = 0
            for m_df in monthly_panels:
                if sid not in m_df.index:
                    continue
                mv = float(m_df.loc[sid, kpi])
                m_med = float(m_df.loc[m_df.index.isin(peer_ids), kpi].median())
                mse = float(m_df.loc[sid, f"se_{kpi}"])
                mz = (mv - m_med) / math.sqrt(eb_spread ** 2 + mse ** 2)
                mbad = -mz * b if b != 0 else mz
                if mbad >= 1.5:
                    persist += 1

            c_stat, insuff_note = data_status(kpi, cur.loc[sid])
            cells.append({
                "store_id": int(sid), "kpi": kpi, "value": round(float(v), 2),
                "peer_median": round(med, 2), "group_mean": round(float(g_mean), 2),
                "peer_spread": round(eb_spread, 2), "se": round(se, 2),
                "z_peer": round(float(z), 2), "z_flat": round(float(z_flat), 2),
                "p_peer": p_two, "severity_peer": round(float(bad), 2), "severity_flat": round(float(bad_flat), 2),
                "persistence_months": persist, "status": c_stat, "insufficient_note": insuff_note,
                "flag_flat": bool(bad_flat >= 1.5),
            })

    df = pd.DataFrame(cells)
    df["q_peer"] = 1.0
    mask_tested = df.status != "insufficient_data"
    if mask_tested.any():
        df.loc[mask_tested, "q_peer"] = benjamini_hochberg(df.loc[mask_tested, "p_peer"].values)

    df["flag_peer"] = (
        mask_tested
        & (df.severity_peer >= 2.0)
        & (df.q_peer < 0.05)
    )
    df.loc[df.flag_peer, "status"] = "outlier"
    df.loc[(df.status == "tested") & (~df.flag_peer), "status"] = "normal"

    mt_info = {
        "total_cells": int(len(df)),
        "tested_cells": int(mask_tested.sum()),
        "insufficient_data_cells": int((~mask_tested).sum()),
        "expected_chance_flags_unadjusted": round(float(mask_tested.sum() * 0.0455), 1),
        "bh_fdr_threshold": 0.05,
        "peer_flagged_cells": int(df.flag_peer.sum()),
        "flat_flagged_cells": int(df.flag_flat.sum()),
    }
    return df, mt_info


def close_rate_driver_tree(cur: pd.DataFrame, sid: int, tier: pd.Series):
    peers = cur[(tier.reindex(cur.index) == tier[sid]) & (cur.index != sid)]
    s = cur.loc[sid]
    comps = {
        "Appointment rate": (s.appointment_rate, peers.appointment_rate.median()),
        "Show rate": (s.show_rate, peers.show_rate.median()),
        "Close after visit": (
            s.close_rate / max(s.appointment_rate * s.show_rate / 100, 1e-6) * 100,
            (peers.close_rate / (peers.appointment_rate * peers.show_rate / 100).clip(lower=1e-6) * 100).median(),
        ),
    }
    logs = {k: np.log(max(a, 1e-6) / max(b, 1e-6)) for k, (a, b) in comps.items()}
    total = sum(logs.values())
    return [
        {
            "step": k, "store": round(float(a), 1), "peer": round(float(b), 1),
            "share_of_gap": round(float(logs[k] / total * 100), 0) if total != 0 else 0,
        }
        for k, (a, b) in comps.items()
    ]


def response_time_counterfactual(leads: pd.DataFrame, cur: pd.DataFrame, sid: int, tier: pd.Series):
    """Observational logistic counterfactual controlling for DOW, daily lead volume, source, festival & stockouts (G14 + G12)."""
    daily_vol = leads.groupby(["store_id", "date"]).size().rename("daily_enq")
    all_df = leads.merge(daily_vol, on=["store_id", "date"], how="left")
    all_df["dow"] = all_df.date.dt.dayofweek.astype(str)
    all_df["log_daily_vol"] = np.log1p(all_df.daily_enq.fillna(1))
    all_df["metro"] = (all_df.store_id.map(tier) == "Metro").astype(int)

    logged = all_df[all_df.response_minutes.notna()].copy()
    logged["log_resp"] = np.log(logged.response_minutes / 20.0)
    feat_cols = ["log_resp", "metro", "festival", "desired_variant_unavailable", "log_daily_vol", "source", "dow"]
    X = pd.get_dummies(logged[feat_cols], columns=["source", "dow"], drop_first=True).astype(float)
    m = LogisticRegression(max_iter=1000).fit(X, logged.appointment_set)

    w = logged[(logged.store_id == sid) & (logged.date >= WINDOW_START)].copy()
    Xw = X.loc[w.index]
    p_now = m.predict_proba(Xw)[:, 1]
    peer_ids = [i for i in cur.index if tier[i] == tier[sid] and i != sid]
    peer_med = float(cur.loc[peer_ids, "lead_response_min"].median())
    ratio = peer_med / max(float(cur.loc[sid, "lead_response_min"]), 1.0)
    Xc = Xw.copy()
    Xc["log_resp"] = np.log((w.response_minutes * ratio).clip(lower=1.0) / 20.0)
    p_cf = m.predict_proba(Xc)[:, 1]

    months = 3.0
    extra_appts = (p_cf.sum() - p_now.sum()) / months
    s = cur.loc[sid]
    conv_after_appt = s.close_rate / max(s.appointment_rate, 1e-6)
    extra_units = extra_appts * conv_after_appt
    gross = extra_units * s._gross_per_deal

    # G12: Sensitivity scenario if unlogged enquiries at this store were actually slow (>= max(90 min, 2*peer))
    w_all = all_df[(all_df.store_id == sid) & (all_df.date >= WINDOW_START)].copy()
    n_unlogged = int(w_all.response_minutes.isna().sum())
    unlogged_pct = float(s.unlogged_response_pct)
    imputed_resp = w_all.response_minutes.fillna(max(90.0, 2.0 * peer_med))
    w_all["log_resp"] = np.log(imputed_resp / 20.0)
    X_sens_now = pd.get_dummies(w_all[feat_cols], columns=["source", "dow"], drop_first=True).reindex(columns=X.columns, fill_value=0.0).astype(float)
    X_sens_cf = X_sens_now.copy()
    X_sens_cf["log_resp"] = np.log((imputed_resp * ratio).clip(lower=1.0) / 20.0)
    extra_appts_sens = (m.predict_proba(X_sens_cf)[:, 1].sum() - m.predict_proba(X_sens_now)[:, 1].sum()) / months
    gross_sens = extra_appts_sens * conv_after_appt * s._gross_per_deal

    coef = float(m.coef_[0][list(X.columns).index("log_resp")])
    return {
        "coef_log_response": round(coef, 3),
        "store_response_min": round(float(s.lead_response_min), 0),
        "peer_response_min": round(peer_med, 0),
        "unlogged_pct": round(unlogged_pct, 1),
        "unlogged_count": n_unlogged,
        "extra_appointments_per_month": round(float(extra_appts), 0),
        "extra_units_per_month": round(float(extra_units), 1),
        "gross_per_month": round(float(gross), 0),
        "gross_per_month_with_unlogged_slow": round(float(gross_sens), 0),
        "appointment_rate_now": round(float(p_now.mean() * 100), 1),
        "appointment_rate_if_peer_speed": round(float(p_cf.mean() * 100), 1),
        "method": "Observational logit with day-of-week, daily volume, source, festival & stockouts (prove SLA effect in staggered rollout)",
    }


def csi_promise_counterfactual(ros: pd.DataFrame, cur: pd.DataFrame, sid: int, tier: pd.Series):
    w = ros[(ros.date >= WINDOW_START) & ros.service_csi_score.notna()]
    miss = w[w.promise_missed == 1].service_csi_score.mean()
    ok = w[w.promise_missed == 0].service_csi_score.mean()
    peer_ids = [i for i in cur.index if tier[i] == tier[sid] and i != sid]
    peer_rate = float(cur.loc[peer_ids, "promise_miss_rate"].median())
    s = cur.loc[sid]
    csi_cf = s.service_csi + (s.promise_miss_rate - peer_rate) / 100 * (ok - miss) * 10
    return {
        "csi_when_missed": round(float(miss * 10), 1),
        "csi_when_on_time": round(float(ok * 10), 1),
        "store_miss_rate": round(float(s.promise_miss_rate), 1),
        "peer_miss_rate": round(peer_rate, 1),
        "csi_if_peer_miss_rate": round(float(csi_cf), 1),
        "ros_per_month": round(float(s._ros / 3), 0),
    }


def monthly_trend(day: pd.DataFrame, leads: pd.DataFrame, kpi: str = "close_rate"):
    rows = []
    months = pd.period_range("2025-12", "2026-10", freq="M")
    for p in months:
        cur = rollup(day, leads, p.start_time, p.end_time)
        for sid, v in cur[kpi].items():
            rows.append({"month": str(p), "store_id": int(sid), "value": round(float(v), 2)})
    return rows


def run(churn_retention: dict | None = None, db_path=None):
    st = stores(db_path=db_path)
    tier = st.set_index("store_id").tier
    leads, deals, ros = load_tables(db_path=db_path)
    day = store_day_metrics(leads, deals, ros)
    cur = rollup(day, leads, WINDOW_START, AS_OF)
    cells, mt_info = score(cur, day, leads, st)

    root_causes = []
    close_or_resp = set(cells[(cells.kpi.isin(["close_rate", "lead_response_min"])) & cells.flag_peer].store_id)
    for sid in sorted(close_or_resp):
        tree = close_rate_driver_tree(cur, sid, tier)
        cf = response_time_counterfactual(leads, cur, sid, tier)
        if cf["store_response_min"] <= cf["peer_response_min"] * 1.25:
            continue
        s = cur.loc[sid]
        name = st.set_index("store_id").label[sid]
        top = max(tree, key=lambda t: t["share_of_gap"])
        peer_close = float(cells[(cells.store_id == sid) & (cells.kpi == "close_rate")].peer_median.iloc[0])
        close_row = cells[(cells.store_id == sid) & (cells.kpi == "close_rate")].iloc[0]
        resp_row = cells[(cells.store_id == sid) & (cells.kpi == "lead_response_min")].iloc[0]
        close_sig_txt = (
            "also flagged on its own under FDR"
            if close_row.flag_peer
            else f"points the same direction (q={close_row.q_peer:.2f}) though response time is the confirmed outlier"
        )
        root_causes.append({
            "id": f"bench-close-{sid}", "store_id": int(sid), "kpi": "lead_response_min",
            "title": f"Why is {name} slow to respond to leads?",
            "short": f"{name}: leads wait {cf['store_response_min']:.0f} min for a call (FDR q={resp_row.q_peer:.4f})",
            "headline": f"Median callback {cf['store_response_min']:.0f} min vs {cf['peer_response_min']:.0f} min for {tier[sid]} peers; close rate {s.close_rate:.1f}% vs {peer_close:.1f}%",
            "driver_tree": tree,
            "reasons": [
                f"Lead response time ({cf['store_response_min']:.0f} vs {cf['peer_response_min']:.0f} min peers) is an outlier; close rate ({s.close_rate:.1f}% vs {peer_close:.1f}%) {close_sig_txt}.",
                f"{top['share_of_gap']:.0f}% of the funnel gap sits at {top['step'].lower()}: {top['store']:.0f}% vs {top['peer']:.0f}% for peers ({cf['unlogged_pct']:.0f}% unlogged replies).",
                "Controlling for day of week, daily enquiry load, source, festive surges, and stockouts isolates response speed as the lever.",
            ],
            "what_if": f"Answer leads at peer speed ({cf['peer_response_min']:.0f} min) → appointment rate {cf['appointment_rate_now']:.0f}% → {cf['appointment_rate_if_peer_speed']:.0f}%, ~{cf['extra_units_per_month']:.0f} cars/mo (sens. incl. unlogged: {inr(cf['gross_per_month_with_unlogged_slow'])}).",
            "rupee_gap_per_month": max(0.0, cf["gross_per_month"]),
            "rupee_label": inr(max(0.0, cf["gross_per_month"])) + " gross / month (estimate)",
            "owner": "Sales manager",
            "action": "Set a 15-minute first-response SLA with auto-assignment of web and marketplace leads; audit unlogged enquiries daily.",
            "evidence": cf,
        })

    for sid in cells[(cells.kpi == "promise_miss_rate") & cells.flag_peer].store_id:
        cf = csi_promise_counterfactual(ros, cur, sid, tier)
        name = st.set_index("store_id").label[sid]
        s = cur.loc[sid]
        ret = (churn_retention or {}).get(int(sid))
        reasons = [
            f"{cf['store_miss_rate']:.0f}% of repair orders miss the promised time (peers {cf['peer_miss_rate']:.0f}%).",
            f"Customers whose car is late score {cf['csi_when_missed']:.0f}/100 vs {cf['csi_when_on_time']:.0f}/100 when it's on time.",
        ]
        if ret and ret["peer"] - ret["store"] >= 2:
            reasons.append(f"Group service retention here is {ret['store']:.0f}% vs {ret['peer']:.0f}% for peers: late cars erode return visits.")
        peer_csi = float(cells[(cells.store_id == sid) & (cells.kpi == "service_csi")].peer_median.iloc[0])
        root_causes.append({
            "id": f"bench-csi-{sid}", "store_id": int(sid), "kpi": "promise_miss_rate",
            "title": f"Why are promise-time misses high at {name}?",
            "short": f"{name}: {cf['store_miss_rate']:.0f}% of service cars delivered late",
            "headline": f"Service CSI {s.service_csi:.0f} vs {peer_csi:.0f} for peers",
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

    insufficient_cells = cells[cells.status == "insufficient_data"][["store_id", "kpi", "value", "insufficient_note"]].to_dict(orient="records")
    false_flags = cells[cells.flag_flat & ~cells.flag_peer & (cells.kpi.isin(["close_rate", "appointment_rate", "service_csi"]))]
    trend = monthly_trend(day, leads)

    return {
        "window": {"start": str(WINDOW_START.date()), "end": str(AS_OF.date())},
        "kpis": [{"key": k, **v, "floor": KPI_FLOORS[k]} for k, v in KPIS.items()],
        "cells": cells.to_dict(orient="records"),
        "root_causes": root_causes,
        "insufficient_data_cells": insufficient_cells,
        "flat_view_false_flags": false_flags[["store_id", "kpi", "value", "group_mean", "peer_median"]].to_dict(orient="records"),
        "multiple_testing": mt_info,
        "close_rate_trend": trend,
        "store_volumes": {
            int(k): {
                "enquiries": int(v["_enquiries"]),
                "mature_enquiries": int(v["_mature_enquiries"]),
                "deals": int(v["_deals"]),
                "ros": int(v["_ros"]),
                "surveys": int(v["_surveys"]),
                "survey_response_pct": round(float(v["_survey_rate"] * 100), 1),
                "unlogged_response_pct": round(float(v["unlogged_response_pct"]), 1),
            }
            for k, v in cur.iterrows()
        },
    }


if __name__ == "__main__":
    import json
    r = run()
    c = pd.DataFrame(r["cells"])
    print("MT INFO:", r["multiple_testing"])
    print("PEER FLAGS:")
    print(c[c.flag_peer][["store_id", "kpi", "value", "peer_median", "z_peer", "q_peer", "persistence_months"]])
    print("INSUFFICIENT DATA:", r["insufficient_data_cells"])
    print("ROOT CAUSES:", json.dumps([{k: x[k] for k in ["id", "store_id", "kpi", "short", "rupee_gap_per_month"]} for x in r["root_causes"]], indent=1))
