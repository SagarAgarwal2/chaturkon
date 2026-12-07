"""Run every module and write artifacts/pulse.json (what the API and the app read)."""
from __future__ import annotations

import json
import time
import warnings

warnings.filterwarnings("ignore")

import pandas as pd

import benchmark
import churn
import days_to_sell
import fni
from common import ARTIFACTS, AS_OF, ASSUMPTIONS, inr, load, stores


def main():
    t = time.time()
    print("2.1 churn & win-back ...")
    ch = churn.run()
    print("2.2 benchmarking ...")
    bm = benchmark.run(churn_retention=ch["store_retention"])
    print("2.3 days-to-sell ...")
    dts = days_to_sell.run()
    print("2.4 F&I fairness ...")
    fa = fni.run()

    st = stores()
    store_rc = next((r for r in bm["root_causes"] if r["kpi"] == "close_rate"), None)

    value = [
        {"module": "2.1 Churn & win-back", "line": "Service retention",
         "per_month": ch["value"]["targeted_value_per_month"], "proof": "Holdout-proven",
         "how": (f"Randomised pilot: {ch['pilot']['offer_group']} customers got the offer, {ch['pilot']['holdout_group']} did not. "
                 f"Among held-out customers the model ranked top 30%, the offer lifted returns by {ch['pilot']['lift_top30_by_model_pts']:.0f} pts "
                 f"(vs {round(ch['pilot']['lift_rest_pts']) or 0:+d} pts for the rest). Value = {ch['value']['persuadables_per_month']} persuadables/month × lift × "
                 f"{inr(ch['value']['customer_value'])} service gross per kept customer.")},
        {"module": "2.2 Benchmarking", "line": "Store performance",
         "per_month": sum(r["rupee_gap_per_month"] for r in bm["root_causes"]), "proof": "Estimate: prove with staggered store rollout",
         "how": "Gap to peer median converted to units and gross using each store's own gross per deal; Store 4's response-time fix is modelled from 43k leads."},
        {"module": "2.3 Days-to-sell", "line": "Stock turn",
         "per_month": dts["lot_summary"]["cost_at_risk"], "proof": "Estimate: prove with car-level holdout",
         "how": f"Excess days vs each car's best-practice forecast × holding cost ({ASSUMPTIONS['holding_cost_pct_per_day'] * 100:.2f}% of price per day), current lot of {dts['lot_summary']['on_lot']} cars."},
        {"module": "2.4 F&I fairness", "line": "F&I risk",
         "per_month": fa["chargeback_exposure_per_month"], "proof": "Exposure, not profit",
         "how": "Chargebacks from add-on cancellations above the group's normal rate on flagged advisors. Regulatory and reputation risk not priced."},
    ]

    # Home feed: the next moves, ranked by rupees
    actions = []
    if store_rc:
        actions.append({"module": "benchmark", "ref": store_rc["id"], "title": store_rc["short"],
                        "text": store_rc["what_if"], "rupees": store_rc["rupee_gap_per_month"], "owner": store_rc["owner"]})
    for r in bm["root_causes"]:
        if r is not store_rc and r["rupee_gap_per_month"]:
            actions.append({"module": "benchmark", "ref": r["id"], "title": r["short"],
                            "text": r["what_if"], "rupees": r["rupee_gap_per_month"], "owner": r["owner"]})
    actions.append({"module": "churn", "ref": "call-list", "title": f"Call {min(25, len(ch['call_list']))} persuadable customers this week",
                    "text": f"{ch['segments'].get('Persuadable', 0)} customers due for service in the next 60 days will likely lapse but respond to an offer.",
                    "rupees": ch["value"]["targeted_value_per_month"], "owner": "Service advisor"})
    top_store = max(dts["store_view"], key=lambda s: s["cost_at_risk"])
    actions.append({"module": "dts", "ref": "lot", "title": f"Fix {dts['lot_summary']['flagged']} ageing listings",
                    "text": f"{top_store['store']} has {top_store['flagged']} of them; main lever: {top_store['main_lever'].lower()}.",
                    "rupees": dts["lot_summary"]["cost_at_risk"], "owner": "Used-car manager"})
    for c in fa["cards"]:
        actions.append({"module": "fni", "ref": c["id"], "title": c["title"], "text": c["headline"],
                        "rupees": None, "owner": c["owner"], "risk": True})

    out = {
        "meta": {"as_of": str(AS_OF.date()), "generated_seconds": round(time.time() - t, 1),
                 "group": "Synthetic 12-store group (Rajasthan + NCR)", "assumptions": ASSUMPTIONS},
        "stores": st.to_dict(orient="records"),
        "benchmark": bm, "churn": ch, "dts": dts, "fni": fa,
        "value": value, "actions": actions,
    }
    (ARTIFACTS / "pulse.json").write_text(json.dumps(out, default=str))
    # ground-truth check
    truth = json.loads((load.__globals__["RAW"] / "ground_truth.json").read_text())["planted"]
    checks = {
        "Store 4 close-rate flag": any(r["store_id"] == truth["slow_lead_response_store"] and r["kpi"] == "close_rate" for r in bm["root_causes"]),
        "Store 9 promise-time flag": any(r["store_id"] == truth["service_promise_miss_store"] for r in bm["root_causes"]),
        "Store 10 top ageing store": top_store["store_id"] == truth["poor_photo_store"],
        "Obvious F&I pusher found": any(c["advisor_id"] == truth["pushy_advisor_obvious"] for c in fa["cards"]),
        "Hidden F&I pusher found": any(c["advisor_id"] == truth["pushy_advisor_targeted"] for c in fa["cards"]),
        "Hidden pusher missed by raw view": not next(a for a in fa["advisors"] if a["advisor_id"] == truth["pushy_advisor_targeted"])["flag_raw"],
        "Mix-explained advisor not flagged": not next(a for a in fa["advisors"] if a["advisor_id"] == truth["mix_explained_advisor"])["flag_controlled"],
        "Uplift targeting beats blanket offer": ch["pilot"]["lift_top30_by_model_pts"] > ch["pilot"]["lift_all_pts"],
    }
    out["meta"]["checks"] = checks
    (ARTIFACTS / "pulse.json").write_text(json.dumps(out, default=str))
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print(f"wrote artifacts/pulse.json in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
