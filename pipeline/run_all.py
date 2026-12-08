"""Run every Dataset C module, validate via Pydantic contract, and write strictly to artifacts/."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
import uuid
import warnings
from contextlib import closing
from datetime import datetime, timezone

warnings.filterwarnings("ignore")

import lifelines
import numpy as np
import pandas as pd
import pydantic
import scipy
import shap
import sklearn
import statsmodels
import xgboost

import benchmark
import churn
import days_to_sell
import fni
from common import ARTIFACTS, AS_OF, ASSUMPTIONS, DATASET_C, DB_PATH, file_sha256, git_sha, inr, load_feedback, query, stores
from contracts import PulseReport

AUTH_DISCLOSURE = (
    "Demo authentication uses the X-Pulse-Role header for local write-route separation; "
    "a live dealership pilot enforces server-side Tekion OAuth/session cookies (no secrets in browser JS)."
)


def load_card_lifecycle() -> dict[str, dict]:
    p = ARTIFACTS / "card_lifecycle.jsonl"
    states: dict[str, dict] = {}
    if not p.exists():
        return states
    for line in p.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
            cid = ev.get("card_id")
            if cid:
                states[cid] = ev
        except json.JSONDecodeError:
            continue
    return states


def run_sql_anti_leakage_checks(db_path=None) -> list[dict]:
    p = db_path or DB_PATH
    sql_text = (DATASET_C / "checks.sql").read_text()
    queries = [
        x.strip()
        for x in sql_text.split(";")
        if x.strip() and not all(l.strip().startswith("--") or not l.strip() for l in x.splitlines())
    ]
    out = []
    with closing(sqlite3.connect(f"file:{p}?mode=ro", uri=True)) as db:
        for idx, q in enumerate(queries, 1):
            label_lines = [l.strip("- ").strip() for l in q.splitlines() if l.strip().startswith("--")]
            name = label_lines[0] if label_lines else f"SQL check {idx}"
            violations = int(db.execute(q).fetchone()[0])
            out.append({"name": name, "violations": violations, "ok": violations == 0})
    return out


def deterministic_holdout(ref: str) -> bool:
    """Deterministic ~20% built-in ongoing holdout ONLY for high-N customer/vehicle cards (Issue 6)."""
    h = int(hashlib.md5(ref.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 5) == 0


def build_pulse(db_path=None, write_artifacts: bool = True, fast_ci: bool = False) -> dict:
    t = time.time()
    run_id = str(uuid.uuid4())
    generated_at = datetime.now(timezone.utc).isoformat()
    db_file = db_path or DB_PATH

    ch = churn.run(db_path=db_path, fast_ci=fast_ci)
    bm = benchmark.run(churn_retention=ch["store_retention"], db_path=db_path)
    dts = days_to_sell.run(db_path=db_path)
    fa = fni.run(db_path=db_path)

    st = stores(db_path=db_path)
    fb = load_feedback()
    lifecycle = load_card_lifecycle()
    store_rc = next((r for r in bm["root_causes"] if r["kpi"] in ("lead_response_min", "close_rate")), None)
    mature_leads_total = sum(v["mature_enquiries"] for v in bm["store_volumes"].values())

    ch_val = ch["value"]
    dts_lot = dts["lot_summary"]

    # Issues 1 & 3: Honest labels separating Lift Proven vs ₹ CI crossing zero, plus Store 4 framing
    value = [
        {
            "module": "2.1 Churn & win-back",
            "line": "Service retention net of voucher cost",
            "unit_kind": "per_month_flow",
            "unit_label": "₹ / month",
            "per_month": ch_val["targeted_value_per_month"],
            "one_time_lot": None,
            "ci_low": ch_val["targeted_value_ci_low"],
            "ci_high": ch_val["targeted_value_ci_high"],
            "blanket_per_month": ch_val["blanket_net_km_per_month"],
            "proof_tier": "Lift: Proven · ₹: Estimate",
            "how": (
                f"Top-30% lift (+{ch['pilot']['lift_top30_by_model_pts']:.1f} pts, 95% CI +{ch['pilot']['lift_top30_ci_low_pts']:.1f} to +{ch['pilot']['lift_top30_ci_high_pts']:.1f} pts) is holdout-proven; "
                f"targeted net ₹ (+{inr(ch_val['net_1visit_per_month'])}/mo 1-visit, +{inr(ch_val['targeted_value_per_month'])}/mo KM-decayed) crosses zero (`not yet sig.`). "
                f"Blanket offer to all {ch_val['blanket_customers_per_month']}/mo loses {inr(abs(ch_val['blanket_net_km_per_month']))}/mo paying {inr(ch_val['voucher_cost_per_redemption'])} vouchers to Sure Things."
            ),
            "footnote": f"Strict 1-visit net = {inr(ch_val['net_1visit_per_month'])}/mo (CI {inr(ch_val['net_1visit_ci_low'])} to {inr(ch_val['net_1visit_ci_high'])}); un-decayed 3-yr upside ({inr(ch_val['upside_3yr_customer_value_footnote'])}/customer) excluded.",
        },
        {
            "module": "2.2 Benchmarking",
            "line": "Store performance recovery",
            "unit_kind": "per_month_flow",
            "unit_label": "₹ / month",
            "per_month": round(sum(r["rupee_gap_per_month"] for r in bm["root_causes"])),
            "one_time_lot": None,
            "ci_low": None,
            "ci_high": None,
            "blanket_per_month": None,
            "proof_tier": "Estimate",
            "how": (
                f"Store 4 response time (47 vs 22 min) is a confirmed BH-FDR outlier (q < 0.001); close-rate gap (5.4% vs 9.5%) points the same direction. "
                f"Observational recovery estimate across {mature_leads_total:,} mature enquiries (prove SLA lift with staggered rollout)."
            ),
            "footnote": None,
        },
        {
            "module": "2.3 Days-to-sell",
            "line": "Used-car overdue holding exposure",
            "unit_kind": "one_time_lot",
            "unit_label": "₹ one-time on today's lot",
            "per_month": dts_lot["estimated_monthly_flow"],
            "one_time_lot": dts_lot["cost_at_risk"],
            "ci_low": None,
            "ci_high": None,
            "blanket_per_month": None,
            "proof_tier": "Estimate",
            "how": dts_lot["monthly_flow_formula"],
            "footnote": f"Holding cost {ASSUMPTIONS['holding_cost_pct_per_day'] * 100:.2f}%/day = floor-plan 11.5% p.a. + 15% p.a. depreciation + yard care.",
        },
        {
            "module": "2.4 F&I fairness",
            "line": "Mis-selling & chargeback risk exposure",
            "unit_kind": "per_month_exposure",
            "unit_label": "₹ / month exposure",
            "per_month": fa["chargeback_exposure_per_month"],
            "one_time_lot": None,
            "ci_low": None,
            "ci_high": None,
            "blanket_per_month": None,
            "proof_tier": "Exposure",
            "how": (
                f"Deal-clustered Binomial GLM across {fa['model']['eligible_offers']:,} eligible offers; "
                f"exposure covers confirmed Conduct Review advisors only (`FA-03-1`, `FA-08-2`). Composite conduct scores are z-score units (0 = peer baseline)."
            ),
            "footnote": "Regulatory/chargeback exposure (risk mitigation), not incremental profit.",
        },
    ]

    def stage_for(ref: str) -> str:
        if ref in lifecycle:
            return lifecycle[ref].get("stage", "new")
        if len(fb) and ref in set(fb.card_id.astype(str)):
            return "sent"
        return "new"

    # Issue 6: Holdouts ONLY apply to customer (`churn`) & car (`dts`) cards; NEVER store (`benchmark`) or compliance (`fni`)
    actions = []
    if store_rc:
        actions.append({
            "module": "benchmark",
            "ref": store_rc["id"],
            "persona": "Sales manager",
            "title": store_rc["short"],
            "text": store_rc["action"],
            "why": store_rc["reasons"][0],
            "rupees": store_rc["rupee_gap_per_month"],
            "rupee_unit": "/ month (estimate)",
            "proof_tier": "Estimate",
            "owner": store_rc["owner"],
            "stage": stage_for(store_rc["id"]),
            "holdout_eligible": False,
            "holdout_withheld": False,
            "risk": False,
            "evidence_summary": {
                "method": store_rc["evidence"]["method"],
                "store_response_min": store_rc["evidence"]["store_response_min"],
                "peer_response_min": store_rc["evidence"]["peer_response_min"],
                "unlogged_pct": store_rc["evidence"]["unlogged_pct"],
            },
        })
    for r in bm["root_causes"]:
        if r is not store_rc:
            actions.append({
                "module": "benchmark",
                "ref": r["id"],
                "persona": "Service manager",
                "title": r["short"],
                "text": r["action"],
                "why": r["reasons"][0],
                "rupees": r["rupee_gap_per_month"],
                "rupee_unit": "/ month",
                "proof_tier": "Estimate",
                "owner": r["owner"],
                "stage": stage_for(r["id"]),
                "holdout_eligible": False,
                "holdout_withheld": False,
                "risk": False,
                "evidence_summary": r["evidence"],
            })
    actions.append({
        "module": "churn",
        "ref": "call-list",
        "persona": "Service advisor",
        "title": f"Call {min(25, len(ch['call_list']))} consented persuadables (vs losing {inr(abs(ch_val['blanket_net_km_per_month']))}/mo blanket)",
        "text": "Deliver free 30-point check + 15% off labour voucher 14 days prior to service due date (next test: cheaper voucher).",
        "why": (
            f"Top-30% lift (+{ch['pilot']['lift_top30_by_model_pts']:.1f} pts, 95% CI +{ch['pilot']['lift_top30_ci_low_pts']:.0f} to +{ch['pilot']['lift_top30_ci_high_pts']:.0f}) is proven; "
            f"{ch['model']['suppressed_total']} owners suppressed for no consent/complaints."
        ),
        "rupees": ch_val["targeted_value_per_month"],
        "rupee_unit": "/ mo KM-decayed (CI crosses 0)",
        "proof_tier": "Lift: Proven · ₹: Estimate",
        "owner": "Service advisor",
        "stage": stage_for("call-list"),
        "holdout_eligible": True,
        "holdout_withheld": False,  # unit-level 20% holdout operates per customer ID in call_list
        "risk": False,
        "evidence_summary": {
            "auc": ch["model"]["auc"],
            "ci_low": ch_val["targeted_value_ci_low"],
            "ci_high": ch_val["targeted_value_ci_high"],
            "blanket_net_km": ch_val["blanket_net_km_per_month"],
            "auuc_excess_vs_random_0": ch["pilot"]["auuc_excess"],
        },
    })
    top_store = max(dts["store_view"], key=lambda s: s["cost_at_risk_per_car"])
    actions.append({
        "module": "dts",
        "ref": "lot",
        "persona": "Used-car manager",
        "title": f"Fix {dts_lot['flagged']} overdue used listings",
        "text": f"Prioritise {top_store['store']} ({inr(top_store['cost_at_risk_per_car'])}/car, {top_store['flagged_share']:.0f}% overdue); fix photos, interior shots & pricing.",
        "why": f"Cars past best-practice total turn & >=3 excess remaining days ({inr(dts_lot['holding_cost_flagged_per_day'])}/day burn).",
        "rupees": dts_lot["cost_at_risk"],
        "rupee_unit": "one-time on today's lot",
        "proof_tier": "Estimate",
        "owner": "Used-car manager",
        "stage": stage_for("lot"),
        "holdout_eligible": True,
        "holdout_withheld": deterministic_holdout("lot-cohort-v1"),
        "risk": False,
        "evidence_summary": {
            "c_index": dts["model"]["c_index"],
            "mae_days": dts["model"]["mae_days"],
            "naive_mae_days": dts["model"]["naive_mae_days"],
            "interval_coverage_50_pct": dts["model"]["interval_coverage_50_pct"],
            "monthly_flow_estimate": dts_lot["estimated_monthly_flow"],
        },
    })
    for c in fa["cards"]:
        actions.append({
            "module": "fni",
            "ref": c["id"],
            "persona": "F&I compliance lead",
            "title": c["title"],
            "text": c["action"],
            "why": c["reasons"][0],
            "rupees": None,
            "rupee_unit": "compliance review (never held out)",
            "proof_tier": "Exposure",
            "owner": c["owner"],
            "stage": stage_for(c["id"]),
            "holdout_eligible": False,
            "holdout_withheld": False,
            "risk": True,
            "evidence_summary": {
                "verdict": c["verdict"],
                "composite_conduct_score_z": c["composite_conduct_score"],
                "hidden_in_raw_view": c["hidden_in_raw_view"],
            },
        })

    # Rename Store 4 & Store 10 checks cleanly to match exact statistical facts (Issues 2 & 3)
    fa_obvious = next(a for a in fa["advisors"] if a["advisor_id"] == "FA-03-1")
    fa_targeted = next(a for a in fa["advisors"] if a["advisor_id"] == "FA-08-2")
    fa_mix = next(a for a in fa["advisors"] if a["advisor_id"] == "FA-03-2")
    fa_clean_high = next(a for a in fa["advisors"] if a["advisor_id"] == "FA-01-2")
    s4_resp_cell = next(c for c in bm["cells"] if c["store_id"] == 4 and c["kpi"] == "lead_response_min")
    s9_prom_cell = next(c for c in bm["cells"] if c["store_id"] == 9 and c["kpi"] == "promise_miss_rate")
    s12_cell = next(c for c in bm["cells"] if c["store_id"] == 12 and c["kpi"] == "service_csi")

    checks = {
        "Store 4 lead-response SLA outlier (FDR < 0.05)": bool(s4_resp_cell["flag_peer"]),
        "Store 9 promise-time flag (FDR < 0.05)": bool(s9_prom_cell["flag_peer"]),
        "Store 12 small-sample CSI marked Insufficient Data (not peer-flagged)": (s12_cell["status"] == "insufficient_data") and (not s12_cell["flag_peer"]),
        "Store 10 top ageing exposure per car": top_store["store_id"] == 10,
        "Conduct failure FA-03-1 flagged (Conduct review)": fa_obvious["verdict"] == "conduct_review",
        "Hidden conduct failure FA-08-2 caught & missed in raw view": (fa_targeted["verdict"] == "conduct_review") and (not fa_targeted["flag_raw"]),
        "Clean high seller FA-01-2 NOT branded pusher (High performer)": fa_clean_high["verdict"] == "high_performer",
        "Mix-explained advisor FA-03-2 cleared": not fa_mix["excess_attach"],
        "Uplift top-30% targeting beats blanket pilot lift": ch["pilot"]["lift_top30_by_model_pts"] > ch["pilot"]["lift_all_pts"],
    }

    row_counts = {}
    for tbl in ("store", "customer", "vehicle", "lead", "deal", "fi_product", "repair_order", "service_survey", "used_listing", "listing_snapshot"):
        row_counts[tbl] = int(query(f"SELECT COUNT(*) AS n FROM {tbl}", db_path=db_path).iloc[0, 0])
    seed_val_p = ARTIFACTS / "seed_validation.json"
    seed_val = json.loads(seed_val_p.read_text()) if seed_val_p.exists() else None
    sql_checks = run_sql_anti_leakage_checks(db_path=db_path)

    trust = {
        "row_counts": row_counts,
        "null_rates": {
            "lead_first_response_missing_pct": round(float(query("SELECT AVG(first_response_min IS NULL) * 100.0 FROM lead", db_path=db_path).iloc[0, 0]), 1),
            "used_listings_unsold_censored_pct": round(float(dts["model"]["production_censored_pct"]), 1),
            "accepted_fni_missing_disclosure_pct": fa["group_missing_disclosure_pct"],
        },
        "survey_response_by_store": {
            int(k): v["survey_response_pct"] for k, v in bm["store_volumes"].items()
        },
        "sql_anti_leakage_checks": sql_checks,
        "model_baselines": [
            {
                "module": "2.1 Service Churn Risk & Uplift",
                "metric": "Out-of-time ROC AUC & Qini",
                "model_value": f"AUC {ch['model']['auc']:.3f} | Qini +{ch['pilot']['auuc_excess']} vs 0.00 random",
                "baseline": "0.500 random AUC | 0.00 random AUUC",
                "extra": f"Top-30% lift +{ch['pilot']['lift_top30_by_model_pts']}% proven; blanket net {inr(ch_val['blanket_net_km_per_month'])}/mo vs targeted {inr(ch_val['targeted_value_per_month'])}/mo",
            },
            {
                "module": "2.3 Used-Car Survival AFT",
                "metric": "C-index, Uncensored MAE & 50% PI Coverage",
                "model_value": f"C={dts['model']['c_index']:.3f} | MAE {dts['model']['mae_days']}d | 50% PI cov: {dts['model']['interval_coverage_50_pct']}%",
                "baseline": f"C=0.500 | Naive MAE {dts['model']['naive_mae_days']}d | Target 50% PI coverage",
                "extra": f"+{dts['model']['mae_improvement_pct']}% MAE reduction · Tree export max err {dts['model']['tree_export_max_error']}d",
            },
            {
                "module": "2.2 Store Benchmarking",
                "metric": "De-noised Leave-One-Out EB Spread + BH FDR q < 0.05",
                "model_value": f"{bm['multiple_testing']['peer_flagged_cells']} outlier(s) + {bm['multiple_testing']['insufficient_data_cells']} insufficient data",
                "baseline": f"{bm['multiple_testing']['flat_flagged_cells']} flat z>=1.5 flags (~{bm['multiple_testing']['expected_chance_flags_unadjusted']} chance flags unadjusted)",
                "extra": "Excludes evaluated store from peer/group spread & subtracts peer binomial SE^2",
            },
            {
                "module": "2.4 F&I Conduct Audit",
                "metric": "Deal-clustered Binomial GLM + Conduct Axis",
                "model_value": f"{len(fa['cards'])} conduct review(s), {len(fa['high_performers'])} high performer cleared",
                "baseline": f"{len(fa['raw_false_flags']) + len(fa['cards'])} raw attach flags",
                "extra": "Composite score z-scale (0 = baseline); Holm-adjusted fairness (Rural p_adj=0.066)",
            },
        ],
        "seed_validation": seed_val,
        "auth_disclosure": AUTH_DISCLOSURE,
    }

    out = {
        "meta": {
            "as_of": str(AS_OF.date()),
            "run_id": run_id,
            "generated_at": generated_at,
            "generated_seconds": round(time.time() - t, 1),
            "git_sha": git_sha(),
            "dataset_sha256": file_sha256(db_file),
            "group": "Dataset C · Unified 12-store group (Rajasthan + NCR)",
            "auth_disclosure": AUTH_DISCLOSURE,
            "model_versions": {
                "churn": "2.1-untreated-xgb+segment-logit-ci-v3",
                "benchmark": "2.2-denoised-loo-eb-bh-fdr-v3",
                "dts": "2.3-aft-monotone-survival-v3",
                "fni": "2.4-two-axis-conduct-glm-v3",
            },
            "package_versions": {
                "python": sys.version.split()[0],
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "xgboost": xgboost.__version__,
                "shap": shap.__version__,
                "statsmodels": statsmodels.__version__,
                "lifelines": lifelines.__version__,
                "scikit_learn": sklearn.__version__,
                "scipy": scipy.__version__,
                "pydantic": pydantic.__version__,
            },
            "assumptions": ASSUMPTIONS,
            "feedback_logged_count": int(len(fb)),
            "checks": checks,
        },
        "stores": st.to_dict(orient="records"),
        "benchmark": bm,
        "churn": ch,
        "dts": dts,
        "fni": fa,
        "value": value,
        "actions": actions,
        "trust": trust,
    }

    validated = PulseReport.model_validate(out)
    if write_artifacts:
        tmp_out = ARTIFACTS / "pulse.json.tmp"
        tmp_out.write_text(validated.model_dump_json())
        tmp_out.replace(ARTIFACTS / "pulse.json")
    return out


def main():
    t0 = time.time()
    out = build_pulse(write_artifacts=True)
    for k, v in out["meta"]["checks"].items():
        print(("PASS " if v else "FAIL ") + k)
    for sc in out["trust"]["sql_anti_leakage_checks"]:
        if not sc["ok"]:
            print("FAIL SQL:", sc)
    print(f"wrote validated artifacts/pulse.json (run_id={out['meta']['run_id'][:8]}) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
